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
import json
import time
from pathlib import Path

import numpy as np

CHUNK = 10
POS_IDX = {"left": (0, 3), "right": (18, 21)}        # wrist positions in the state vector (demo_rec.state_names)
ACT_POS = {"left": (0, 3), "right": (8, 11)}         # and in the action vector (demo_rec.action_names)


def stance_of(state: np.ndarray, meta: dict) -> np.ndarray:
    """The pelvis position for a state row: the episode's start stance plus the recorded steps."""
    st0 = np.asarray(meta["stance0"], np.float32)
    names = meta["state_names"]
    dy, dx = state[..., names.index("stance.dy")], state[..., names.index("stance.dx")]
    return st0 + np.stack([dx, dy, np.zeros_like(dx)], axis=-1)


def relative(state: np.ndarray, action: np.ndarray, meta: dict) -> tuple[np.ndarray, np.ndarray]:
    """Wrist positions minus the pelvis, in the state and the action (copies)."""
    s, a = state.copy(), action.copy()
    st = stance_of(state, meta)
    for side in ("left", "right"):
        i, j = POS_IDX[side]
        s[..., i:j] -= st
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


def load(demos: Path, skill: str | None = None):
    eps, bad = [], 0
    for f in sorted(demos.glob("s*.npz")):
        if time.time() - f.stat().st_mtime < 30:      # still being written by a running episode
            continue
        try:
            z = np.load(f)
            meta = json.loads(str(z["meta"]))
            if not meta.get("success"):
                continue
            z["images"].shape
        except Exception:                               # cut off (a stopped job): skip it
            bad += 1
            continue
        meta = with_stance0(meta)
        s, a = relative(z["state"], z["action"], meta)
        if a.shape[1] == 18:                            # recorded before the grip's mode was (demo_rec): it was auto
            a = np.concatenate([a, np.tile(np.array([1, 0, 0, 1, 0, 0], a.dtype), (len(a), 1))], axis=1)
        if skill:                                       # one phase of the task only (demo_rec's skill labels)
            if "skill" not in z.files:
                continue
            keep = z["skill"] == skill
            if keep.sum() < 10:
                continue
            idx = np.nonzero(keep)[0]
            eps.append((z["images"][idx], s[idx].astype(np.float32), a[idx].astype(np.float32)))
            continue
        eps.append((z["images"], s.astype(np.float32), a.astype(np.float32)))
    if bad:
        print(f"skipped {bad} unreadable demo files", flush=True)
    return eps


def build(state_dim: int, action_dim: int):
    import torch
    import torch.nn as nn
    import torchvision

    class Policy(nn.Module):
        def __init__(self):
            super().__init__()
            net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)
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

    eps = [e for d in a.demos.split(",") for e in load(Path(d), a.skill)]
    # every frame is held in memory (150 kB each): above max_frames, whole episodes are dropped at random (the PC has
    # 32 GB; the put-on's 136k frames took ~20 GB)
    rng0 = np.random.default_rng(1)
    while sum(len(e[1]) for e in eps) > a.max_frames and len(eps) > 1:
        eps.pop(int(rng0.integers(len(eps))))       # several folders: demos + DAgger corrections
    if not eps:
        raise SystemExit("no successful demonstrations with stance0 in " + a.demos)
    S = np.concatenate([e[1] for e in eps])
    A = np.concatenate([e[2] for e in eps])
    norm = {"s_mean": S.mean(0), "s_std": S.std(0) + 1e-3, "a_mean": A.mean(0), "a_std": A.std(0) + 1e-3}
    # samples: (episode, t) -> image t, state t, actions t .. t+CHUNK-1 (the last one repeated past the end)
    index = [(i, t) for i, e in enumerate(eps) for t in range(len(e[1]))]
    rng = np.random.default_rng(0)
    rng.shuffle(index)
    n_val = max(1, len(index) // 20)
    val, tr = index[:n_val], index[n_val:]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = build(S.shape[1], A.shape[1]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sm, ss = (torch.tensor(norm[k], device=dev) for k in ("s_mean", "s_std"))
    am, ast = (torch.tensor(norm[k], device=dev) for k in ("a_mean", "a_std"))

    def batch(items):
        imgs, sts, acts = [], [], []
        for i, t in items:
            im, s, ac = eps[i]
            idx = np.minimum(np.arange(t, t + CHUNK), len(ac) - 1)
            imgs.append(im[t]); sts.append(s[t]); acts.append(ac[idx])
        img = torch.from_numpy(np.stack(imgs)).to(dev)
        st = (torch.from_numpy(np.stack(sts)).to(dev) - sm) / ss
        ac = (torch.from_numpy(np.stack(acts)).to(dev) - am) / ast
        if model.training:                              # a little camera jitter: brightness, shift
            img = img.float().mul(torch.empty(len(img), 1, 1, 1, device=dev).uniform_(0.85, 1.15)).clamp(0, 255)
            dx, dy = (int(v) for v in rng.integers(-6, 7, 2))
            img = torch.roll(img, shifts=(dy, dx), dims=(1, 2)).to(torch.uint8)
        return img, st, ac

    print(f"{len(eps)} successful episodes, {len(tr)} train / {len(val)} val samples, state {S.shape[1]}, "
          f"action {A.shape[1]}, chunk {CHUNK}, device {dev}", flush=True)
    t0 = time.time()
    for ep in range(a.epochs):
        model.train()
        rng.shuffle(tr)
        tot = 0.0
        for k in range(0, len(tr), a.batch):
            img, st, ac = batch(tr[k:k + a.batch])
            loss = torch.nn.functional.l1_loss(model(img, st), ac)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss) * len(img)
        model.eval()
        with torch.no_grad():
            vl = sum(float(torch.nn.functional.l1_loss(model(*batch(val[k:k + a.batch])[:2]), batch(val[k:k + a.batch])[2]))
                     * len(val[k:k + a.batch]) for k in range(0, len(val), a.batch)) / len(val)
        print(f"epoch {ep + 1}/{a.epochs}: train L1 {tot / len(tr):.4f}, val L1 {vl:.4f} ({time.time() - t0:.0f} s)",
              flush=True)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "norm": {k: v.tolist() for k, v in norm.items()},
                "state_dim": S.shape[1], "action_dim": A.shape[1], "chunk": CHUNK, "episodes": len(eps)}, out)
    print("saved", out, flush=True)


class Runner:
    """Runs a trained policy in a scene: observe (demo_rec's camera and state), predict a chunk, execute it."""

    def __init__(self, path: str, recorder, meta: dict):
        import torch
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = build(ck["state_dim"], ck["action_dim"]).to(self.dev).eval()
        self.model.load_state_dict(ck["model"])
        self.norm = {k: np.asarray(v, np.float32) for k, v in ck["norm"].items()}
        self.rec, self.meta = recorder, meta

    def chunk(self) -> np.ndarray:
        """The next CHUNK absolute commands (wrist positions back in the room frame)."""
        torch = self.torch
        rec = self.rec
        rec._camera()
        rec.r.update_scene(rec.sc.d, rec.cam)
        img = rec.r.render().copy()
        st = rec.state()
        s_rel, _ = relative(st[None], np.zeros((1, self.model.action_dim), np.float32), self.meta)
        x = (s_rel - self.norm["s_mean"]) / self.norm["s_std"]
        with torch.no_grad():
            out = self.model(torch.from_numpy(img[None]).to(self.dev), torch.from_numpy(x.astype(np.float32)).to(self.dev))
        a = out[0].cpu().numpy() * self.norm["a_std"] + self.norm["a_mean"]
        stn = stance_of(st[None], self.meta)[0]
        for side in ("left", "right"):
            i, j = ACT_POS[side]
            a[:, i:j] += stn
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
    a = ap.parse_args()
    if a.cmd == "train":
        train(a)


if __name__ == "__main__":
    main()
