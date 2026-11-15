"""A visuomotor policy learned from demonstrations (docs/autonomy-plan.md, milestone 1): behaviour cloning with action
chunks, the core of ACT. The head camera (ResNet-18) and the robot's state (demo_rec.state: hands, grips, what they
hold, grip load, reach, stance) predict the next CHUNK commands (1 s at 10 Hz): per hand the wrist position relative to
the pelvis, its quaternion and its grip; and the step along and toward the bed.

    python policy_bc.py train --demos C:/r1ai/demos/takeoff --out C:/r1ai/policies/takeoff.pt [--epochs 30]

Only successful demonstrations are used. Positions are expressed relative to the stance (the pelvis), so a room where
the robot stands elsewhere looks the same to the policy. Runs on the PC's 4070 (needs torch, torchvision).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import warnings
from pathlib import Path

import numpy as np

import policy_data as PD

CHUNK = 10
LEGACY_POS_IDX = {"left": list(range(0, 3)), "right": list(range(18, 21))}
ACT_POS = {"left": (0, 3), "right": (8, 11)}         # and in the action vector (demo_rec.action_names)
GRIP_DIMS = (7, 15)                                  # binary pinch/grip flags in demo_rec.action_names
MODE_SLICES = ((18, 21), (21, 24))                   # 3-way one-hot grip modes (auto, top_layer, firm) per hand


def pick_device(requested: str = "auto") -> str:
    import torch
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def stance_of(state: np.ndarray, meta: dict) -> np.ndarray:
    """The pelvis position for a state row: the episode's start stance plus the recorded steps."""
    st0 = np.asarray(meta["stance0"], np.float32)
    names = meta["state_names"]
    dy, dx = state[..., names.index("stance.dy")], state[..., names.index("stance.dx")]
    return st0 + np.stack([dx, dy, np.zeros_like(dx)], axis=-1)


def relative(state: np.ndarray, action: np.ndarray, meta: dict, *, legacy: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Wrist positions minus the pelvis, in the state and the action (copies)."""
    s, a = state.copy(), action.copy()
    st = stance_of(state, meta)
    positions = LEGACY_POS_IDX if legacy else PD.position_indices(meta)
    for side in ("left", "right"):
        s[..., positions[side]] -= st
        i, j = ACT_POS[side]
        a[..., i:j] -= st
    return s, a


_NOMINAL: dict = {}


def with_stance0(meta: dict) -> dict:
    """meta with the episode's start stance: recorded since cf51449's successor; for earlier demos rebuilt from the
    room (scene.WORLD: the nominal stance moved by the room's edge and stance_y offsets)."""
    if "stance0" in meta:
        return meta
    task = meta["task"]
    if task not in _NOMINAL:
        import scene as S
        sc = S.make_scene(task, threads=1)
        sc.reset(task, 0)
        _NOMINAL[task] = sc.stance0()
    w = meta.get("world") or {}
    st0 = _NOMINAL[task] + np.array([-w.get("edge", 0.0), w.get("stance_y", 0.0), 0.0])
    return {**meta, "stance0": st0.tolist()}


def load(demos: Path, skill: str | None = None, *, with_metadata: bool = False):
    eps, bad = [], 0
    for f in sorted(demos.glob("s*.npz")):
        if time.time() - f.stat().st_mtime < 30:      # still being written by a running episode
            continue
        try:
            with np.load(f, allow_pickle=False) as z:
                meta = json.loads(str(z["meta"]))
                if not meta.get("success"):
                    continue
                image, raw_state, raw_action = z["images"], z["state"], z["action"]
                labels = z["skill"] if "skill" in z.files else None
        except Exception:                               # cut off (a stopped job): skip it
            bad += 1
            continue
        meta = with_stance0(meta)
        # Hash the source once; all contiguous skill slices retain the same parent identity.
        digest = hashlib.sha256()
        with f.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        source = digest.hexdigest()
        PD.validate_episode(PD.Episode(image, raw_state, raw_action, meta, source))
        s, a = relative(raw_state, raw_action, meta)
        if a.shape[1] == 18:                            # recorded before the grip's mode was (demo_rec): it was auto
            a = np.concatenate([a, np.tile(np.array([1, 0, 0, 1, 0, 0], a.dtype), (len(a), 1))], axis=1)
        ranges = [(0, len(s))]
        if skill:
            if labels is None or len(labels) != len(s):
                continue
            keep = labels == skill
            edges = np.diff(np.r_[False, keep, False].astype(int))
            ranges = [(start, stop) for start, stop in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True)
                      if stop - start >= CHUNK]
        for start, stop in ranges:
            episode = PD.Episode(image[start:stop], s[start:stop].astype(np.float32), a[start:stop].astype(np.float32), meta, source)
            eps.append(episode if with_metadata else episode.arrays())
    if bad:
        print(f"skipped {bad} unreadable demo files", flush=True)
    return eps


def build(state_dim: int, action_dim: int, *, pretrained: bool = True, arch: str = "legacy"):
    import torch
    import torch.nn as nn
    import torchvision

    class SpatialSoftmax2d(nn.Module):
        """2D Spatial Softmax (Levine et al.): preserves sub-centimetre cloth-edge and pillow-corner coordinates
        that ResNet's global average pool averages away."""
        def __init__(self, channels: int):
            super().__init__()
            self.log_temp = nn.Parameter(torch.zeros(1, channels, 1))

        def forward(self, feat):                            # (B, C, H, W) -> (B, 3 * C): (E[x], E[y], mean)
            b, c, h, w = feat.shape
            flat = feat.reshape(b, c, h * w) * self.log_temp.exp().clamp(0.1, 20.0)
            prob = torch.softmax(flat, dim=-1)
            ys = torch.linspace(-1.0, 1.0, h, device=feat.device).view(h, 1).expand(h, w).reshape(1, 1, h * w)
            xs = torch.linspace(-1.0, 1.0, w, device=feat.device).view(1, w).expand(h, w).reshape(1, 1, h * w)
            ex = (prob * xs).sum(dim=-1)
            ey = (prob * ys).sum(dim=-1)
            pooled = feat.mean(dim=(-2, -1))
            return torch.cat([ex, ey, pooled], dim=-1)

    class ResBlock(nn.Module):
        def __init__(self, dim: int, dropout: float = 0.1):
            super().__init__()
            self.block = nn.Sequential(
                nn.LayerNorm(dim), nn.GELU(), nn.Linear(dim, dim),
                nn.LayerNorm(dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim, dim),
            )

        def forward(self, x):
            return x + self.block(x)

    if arch == "spatial_v2":
        class SpatialPolicy(nn.Module):
            def __init__(self):
                super().__init__()
                net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT if pretrained else None)
                self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2, net.layer3, net.layer4)
                self.spatial = SpatialSoftmax2d(512)
                self.state = nn.Sequential(nn.Linear(state_dim, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, 256), nn.GELU())
                self.proj = nn.Linear(512 * 3 + 256, 1024)
                self.blocks = nn.Sequential(ResBlock(1024), ResBlock(1024))
                self.out = nn.Sequential(nn.LayerNorm(1024), nn.GELU(), nn.Linear(1024, CHUNK * action_dim))
                self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
                self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
                self.action_dim = action_dim

            def forward(self, img, state):
                x = img.permute(0, 3, 1, 2).float() / 255.0
                x = (x - self.img_mean) / self.img_std
                vis = self.spatial(self.stem(x))
                h = self.blocks(self.proj(torch.cat([vis, self.state(state)], dim=1)))
                return self.out(h).view(-1, CHUNK, self.action_dim)

        return SpatialPolicy()

    class Policy(nn.Module):
        def __init__(self):
            super().__init__()
            net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT if pretrained else None)
            net.fc = nn.Identity()
            self.vision = net
            self.state = nn.Sequential(nn.Linear(state_dim, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU())
            self.head = nn.Sequential(nn.Linear(512 + 256, 1024), nn.ReLU(), nn.Linear(1024, 1024), nn.ReLU(),
                                      nn.Linear(1024, CHUNK * action_dim))
            self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
            self.action_dim = action_dim

        def forward(self, img, state):                  # img uint8 (B, H, W, 3); state normalized (B, D)
            x = img.permute(0, 3, 1, 2).float() / 255.0
            x = (x - self.img_mean) / self.img_std
            h = torch.cat([self.vision(x), self.state(state)], dim=1)
            return self.head(h).view(-1, CHUNK, self.action_dim)

    return Policy()


def train(a):
    import torch
    import torch.nn.functional as F

    arch = getattr(a, "arch", "spatial_v2")
    episodes = [e for d in a.demos.split(",") for e in load(Path(d), a.skill, with_metadata=True)]
    # every frame is held in memory (150 kB each): above max_frames, whole episodes are dropped at random (the PC has
    # 32 GB; the put-on's 136k frames took ~20 GB)
    rng0 = np.random.default_rng(1)
    while sum(len(e.state) for e in episodes) > a.max_frames and len(episodes) > 1:
        episodes.pop(int(rng0.integers(len(episodes))))
    if not episodes:
        raise SystemExit("no successful demonstrations with stance0 in " + a.demos)
    names = episodes[0].meta["state_names"]
    if any(e.meta["state_names"] != names or e.action.shape[1] != episodes[0].action.shape[1] for e in episodes):
        raise ValueError("demonstration schemas differ; use an explicit adapter")
    columns = PD.projection(names, a.observation_profile)
    train_eps, val_eps, split_manifest = PD.split(episodes, a.validation_fraction, a.split_seed, a.group_by)
    norm = PD.statistics(episodes, train_eps, columns)
    norm["s_std"] = np.maximum(norm["s_std"], 0.02).astype(np.float32)
    action_dim = episodes[0].action.shape[1]
    # Keep discrete grip & grip_mode dimensions unscaled (mean=0, std=1) when training with proper classification losses.
    discrete_cols = list(GRIP_DIMS) + ([c for lo, hi in MODE_SLICES for c in range(lo, hi)] if action_dim >= 24 else [])
    if arch == "spatial_v2":
        for c in discrete_cols:
            if c < action_dim:
                norm["a_mean"][c], norm["a_std"][c] = 0.0, 1.0
    eps = [(e.images, e.state[:, columns], e.action) for e in episodes]
    # samples: (episode, t) -> image t, state t, actions t .. t+CHUNK-1 (the last one repeated past the end)
    rng = np.random.default_rng(0)
    tr, val = PD.frame_index(episodes, train_eps), PD.frame_index(episodes, val_eps)
    dev = pick_device(getattr(a, "device", "auto"))
    state_dim = len(columns)
    kw = {"arch": arch} if arch != "legacy" else {}
    model = build(state_dim, action_dim, **kw).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps_per_ep = max(1, (len(tr) + a.batch - 1) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=max(1, a.epochs * steps_per_ep))
    sm, ss = (torch.tensor(norm[k], device=dev) for k in ("s_mean", "s_std"))
    am, ast = (torch.tensor(norm[k], device=dev) for k in ("a_mean", "a_std"))
    cont_mask = torch.ones(action_dim, dtype=torch.bool, device=dev)
    if arch == "spatial_v2":
        for c in discrete_cols:
            if c < action_dim:
                cont_mask[c] = False

    def loss_fn(pred, target):
        if arch != "spatial_v2":
            return F.l1_loss(pred, target)
        l_pose = F.l1_loss(pred[:, :, cont_mask], target[:, :, cont_mask])
        grip_idx = [c for c in GRIP_DIMS if c < action_dim]
        l_grip = F.binary_cross_entropy_with_logits(pred[:, :, grip_idx], target[:, :, grip_idx].clamp(0.0, 1.0)) if grip_idx else 0.0
        l_mode = 0.0
        if action_dim >= 24:
            for lo, hi in MODE_SLICES:
                cls = target[:, :, lo:hi].argmax(dim=-1)
                l_mode = l_mode + F.cross_entropy(pred[:, :, lo:hi].reshape(-1, hi - lo), cls.reshape(-1))
        return l_pose + 0.35 * l_grip + 0.20 * l_mode

    def batch(items):
        imgs, sts, acts = [], [], []
        for i, t in items:
            im, s, ac = eps[i]
            idx = np.minimum(np.arange(t, t + CHUNK), len(ac) - 1)
            imgs.append(im[t]); sts.append(s[t]); acts.append(ac[idx])
        img = torch.from_numpy(np.stack(imgs)).to(dev)
        st = (torch.from_numpy(np.stack(sts)).to(dev) - sm) / ss
        ac = (torch.from_numpy(np.stack(acts)).to(dev) - am) / ast
        if model.training:
            # Photometric jitter ONLY (brightness, contrast, channel tint): NEVER shift pixels without shifting 3D wrist targets!
            gain = torch.empty(len(img), 1, 1, 3, device=dev).uniform_(0.85, 1.15)
            bias = torch.empty(len(img), 1, 1, 1, device=dev).uniform_(-12.0, 12.0)
            img = (img.float() * gain + bias).clamp(0, 255).to(torch.uint8)
            st = st + 0.01 * torch.randn_like(st)
        return img, st, ac

    print(f"{len(eps)} successful episode segments, {split_manifest['groups']} independent groups, {len(tr)} train / {len(val)} val samples, "
          f"state {state_dim} ({a.observation_profile}), action {action_dim}, chunk {CHUNK}, arch {arch}, device {dev}", flush=True)
    t0 = time.time()
    best_val, best_state = float("inf"), None
    for ep in range(a.epochs):
        model.train()
        rng.shuffle(tr)
        tot = 0.0
        for k in range(0, len(tr), a.batch):
            img, st, ac = batch(tr[k:k + a.batch])
            loss = loss_fn(model(img, st), ac)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); sched.step()
            tot += float(loss.detach()) * len(img)
        model.eval()
        with torch.no_grad():
            total_val = 0.0
            for k in range(0, len(val), a.batch):
                img, st, ac = batch(val[k:k + a.batch])
                total_val += float(loss_fn(model(img, st), ac)) * len(img)
            vl = total_val / max(1, len(val))
        if vl <= best_val or best_state is None:
            best_val = vl
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"epoch {ep + 1}/{a.epochs}: train loss {tot / len(tr):.4f}, val loss {vl:.4f} (best {best_val:.4f}, {time.time() - t0:.0f} s)",
              flush=True)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model": best_state or model.state_dict(), "norm": {k: v.tolist() for k, v in norm.items()},
               "state_dim": state_dim, "action_dim": action_dim, "chunk": CHUNK, "episodes": len(eps),
               "data_contract": {"version": 1, "profile": a.observation_profile, "state_names": names,
                                 "state_indices": columns, "normalization": "training episodes only"},
               "split": split_manifest}
    if arch != "legacy":
        payload["arch"] = arch
    torch.save(payload, out)
    print("saved", out, flush=True)


class Runner:
    """Runs a trained policy in a scene: observe (demo_rec's camera and state), predict a chunk, execute with ACT temporal ensembling."""

    def __init__(self, path: str, recorder, meta: dict, ensemble_k: float = 0.2):
        import torch
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.torch = torch
        self.dev = pick_device("auto")
        self.arch = ck.get("arch", "legacy")
        kw = {"pretrained": False, **({"arch": self.arch} if "arch" in ck else {})}
        self.model = build(ck["state_dim"], ck["action_dim"], **kw).to(self.dev).eval()
        self.model.load_state_dict(ck["model"])
        self.norm = {k: np.asarray(v, np.float32) for k, v in ck["norm"].items()}
        self.rec, self.meta = recorder, meta
        self.ensemble_k = ensemble_k
        self._carry: np.ndarray | None = None
        self.contract = ck.get("data_contract")
        if self.contract is not None:
            if not isinstance(self.contract, dict):
                raise ValueError("malformed checkpoint data contract")
            if self.contract.get("version") != 1:
                raise ValueError("unsupported checkpoint data contract; use an explicit migration")
            if self.contract["state_names"] != meta["state_names"]:
                raise ValueError("runtime state feature names differ from the checkpoint")
            if self.contract["state_indices"] != PD.projection(meta["state_names"], self.contract["profile"]):
                raise ValueError("checkpoint observation profile/indices are inconsistent")
        else:
            warnings.warn("legacy checkpoint: oracle state and legacy wrist normalization; retrain for grouped validation", RuntimeWarning)

    def reset(self):
        self._carry = None

    def chunk(self, execute_stride: int = 5) -> np.ndarray:
        """The next CHUNK absolute commands (wrist positions back in the room frame), temporally ensembled with any unexecuted tail."""
        torch = self.torch
        rec = self.rec
        rec._camera()
        rec.r.update_scene(rec.sc.d, rec.cam)
        img = rec.r.render().copy()
        st = rec.state()
        s_rel, _ = relative(st[None], np.zeros((1, self.model.action_dim), np.float32), self.meta, legacy=self.contract is None)
        if self.contract is not None:
            s_rel = s_rel[:, self.contract["state_indices"]]
        x = (s_rel - self.norm["s_mean"]) / self.norm["s_std"]
        with torch.no_grad():
            raw = self.model(torch.from_numpy(img[None]).to(self.dev), torch.from_numpy(x.astype(np.float32)).to(self.dev))[0]
            if self.arch == "spatial_v2":
                raw = raw.clone()
                for c in GRIP_DIMS:
                    if c < raw.shape[-1]:
                        raw[:, c] = torch.sigmoid(raw[:, c])
                if raw.shape[-1] >= 24:
                    for lo, hi in MODE_SLICES:
                        raw[:, lo:hi] = torch.softmax(raw[:, lo:hi], dim=-1)
        a = raw.detach().cpu().numpy() * self.norm["a_std"] + self.norm["a_mean"]
        stn = stance_of(st[None], self.meta)[0]
        for side in ("left", "right"):
            i, j = ACT_POS[side]
            a[:, i:j] += stn
        if self._carry is not None and len(self._carry) > 0:
            n = min(len(self._carry), len(a))
            w_new = np.exp(0.0)
            w_old = np.exp(-self.ensemble_k)
            a[:n] = (w_new * a[:n] + w_old * self._carry[:n]) / (w_new + w_old)
        if 0 < execute_stride < len(a):
            self._carry = a[execute_stride:].copy()
        return a


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--demos", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--max-frames", type=int, default=110_000, help="cap on frames held in memory")
    t.add_argument("--skill", default=None, help="train on one phase only (demo_rec skill label), e.g. put_on_case")
    t.add_argument("--batch", type=int, default=64)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--observation-profile", choices=["proprioceptive", "oracle"], default="proprioceptive",
                   help="oracle explicitly enables simulated semantic/contact state; neither profile proves hardware support")
    t.add_argument("--validation-fraction", type=float, default=0.2)
    t.add_argument("--split-seed", type=int, default=0)
    t.add_argument("--group-by", choices=["all", "reset"], default="all",
                   help="all joins shared collector/scene/take and reset identities; reset is an explicit simulation-only grouping")
    t.add_argument("--arch", choices=["spatial_v2", "legacy"], default="spatial_v2",
                   help="spatial_v2 uses 2D Spatial Softmax + residual fusion + BCE/CE grip losses; legacy keeps global avgpool + L1")
    t.add_argument("--device", default="auto")
    a = ap.parse_args()
    if a.cmd == "train":
        train(a)


if __name__ == "__main__":
    main()
