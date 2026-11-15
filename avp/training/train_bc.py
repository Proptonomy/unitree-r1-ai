"""Behaviour cloning on state: a Pre-LayerNorm Residual Action-Chunking Network (ResMLP) that sees local sensor geometry and short history,
and predicts the next chunk of actions, smooth L1 + binary cross-entropy on pinches.

    python avp/training/train_bc.py --data <dataset folder of one task> --out <file>.pt [--epochs 300] [--device auto]

Key layout-transfer safeguards (fixing the 0/90, 0/50, 0/40 cross-apartment collapse):
  1) Minimum normalization scale (`std >= 0.05`) so low-variance room heights/sizes never amplify out-of-distribution differences by 1000x.
  2) Spawn-origin masking (`stand.{x,y,syaw,cyaw}` masked out by default) and stochastic `t_frac` clock dropout during training so the
     network cannot memorize open-loop walk distances or timestamps from one room and must steer closed-loop on `grasp`, `things`, `goal` and `nav`.
  3) Pre-LN residual blocks + Apple Silicon `mps` / CUDA acceleration.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

CHUNK = 12          # 1.2 s at 10 Hz
CLOSED_DIMS = (9, 19)   # observe.py's action: on or off, cross-entropy; the rest L1
STAND_SLICE = (7, 11)   # stand.x, stand.y, stand.syaw, stand.cyaw in observe.state_names
HISTORY = 3         # state rows given: now, 0.2 s ago, 0.4 s ago
HIDDEN = 1024


def pick_device(requested: str = "auto") -> str:
    import torch
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def stack_history(S: np.ndarray, i: int) -> np.ndarray:
    return np.concatenate([S[max(0, i - 2 * k)] for k in range(HISTORY)])


def mask_spawn_features(X: np.ndarray, state_dim: int, mask_stand: bool = True) -> np.ndarray:
    """Zero out arbitrary spawn-offset features across all history frames so policies transfer to rooms of any size."""
    if not mask_stand:
        return X
    out = X.copy()
    for h in range(HISTORY):
        lo, hi = h * state_dim + STAND_SLICE[0], h * state_dim + STAND_SLICE[1]
        out[..., lo:hi] = 0.0
    return out


def build(state_dim: int, action_dim: int, hidden: int = HIDDEN, dropout: float = 0.1, arch: str = "resmlp"):
    import torch.nn as nn
    in_dim = state_dim * HISTORY
    if arch == "legacy":
        return nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
                             nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout),
                             nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, CHUNK * action_dim))

    class ResBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, hidden),
                nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, hidden),
            )

        def forward(self, x):
            return x + self.net(x)

    return nn.Sequential(
        nn.Linear(in_dim, hidden),
        ResBlock(),
        ResBlock(),
        ResBlock(),
        nn.LayerNorm(hidden),
        nn.GELU(),
        nn.Linear(hidden, CHUNK * action_dim),
    )


def pack_npz(root: Path, out: Path) -> Path:
    """A dataset folder to one small file for a machine with no pyarrow: state, action and split per episode."""
    eps = read_dataset(root)
    np.savez_compressed(out, n=len(eps), **{f"s{i}": e[0] for i, e in enumerate(eps)}, **{f"a{i}": e[1] for i, e in enumerate(eps)}, split=np.array([e[2] for e in eps]))
    return out


def read_dataset(root: Path, balance_procedural: bool = True):
    root = Path(root)
    if root.suffix == ".npz":
        z = np.load(root)
        return [(z[f"s{i}"], z[f"a{i}"], str(z["split"][i])) for i in range(int(z["n"]))]
    import pyarrow.parquet as pq
    proc_train, other_train, val_eps = [], [], []
    for line in (root / "meta/episodes.jsonl").read_text().splitlines():
        e = json.loads(line)
        t = pq.read_table(root / "data/chunk-000" / f"episode_{e['episode_index']:06d}.parquet", columns=["observation.state", "action"])
        item = (np.array(t["observation.state"].to_pylist(), np.float32), np.array(t["action"].to_pylist(), np.float32), e["split"])
        if e["split"] != "train":
            val_eps.append(item)
        elif "/procedural/" in str(e.get("take", "")):
            proc_train.append(item)
        else:
            other_train.append(item)
    if balance_procedural and proc_train and other_train and len(proc_train) < len(other_train):
        # Balance multi-layout procedural episodes (~50/50) so single-room episodes never drown out 90/180-deg turns & varied heights
        rep = min(8, max(1, round(len(other_train) / len(proc_train))))
        return proc_train * rep + other_train + val_eps
    return proc_train + other_train + val_eps


def make_samples(eps, split: str):
    X, Y = [], []
    for S, A, sp in eps:
        if sp != split:
            continue
        for i in range(len(S)):
            X.append(stack_history(S, i))
            idx = np.minimum(np.arange(i, i + CHUNK), len(A) - 1)
            Y.append(A[idx].reshape(-1))
    if not X:
        return np.zeros((0, 0), np.float32), np.zeros((0, 0), np.float32)
    return np.stack(X), np.stack(Y)


def train(a):
    import torch

    eps = read_dataset(Path(a.data))
    state_dim = eps[0][0].shape[1]
    action_dim = eps[0][1].shape[1]
    mask_stand = not getattr(a, "keep_stand", False)
    arch = getattr(a, "arch", "resmlp")
    X, Y = make_samples(eps, "train")
    Xv, Yv = make_samples(eps, "val")
    X = mask_spawn_features(X, state_dim, mask_stand)
    if len(Xv):
        Xv = mask_spawn_features(Xv, state_dim, mask_stand)
    x_mean = X.mean(0)
    x_std = np.maximum(X.std(0), 0.05).astype(np.float32)
    A0 = Y.reshape(-1, action_dim)
    a_mean = A0.mean(0)
    a_std = np.maximum(A0.std(0), 0.02).astype(np.float32)
    for k in CLOSED_DIMS:
        a_mean[k], a_std[k] = 0.0, 1.0
    Ym, Ys = np.tile(a_mean, CHUNK), np.tile(a_std, CHUNK)
    dev = pick_device(a.device)
    net = build(state_dim, action_dim, a.hidden, arch=arch).to(dev)
    tx = torch.from_numpy((X - x_mean) / x_std).to(dev)
    ty = torch.from_numpy((Y - Ym) / Ys).to(dev)
    vx = torch.from_numpy((Xv - x_mean) / x_std).to(dev) if len(Xv) else None
    vy = torch.from_numpy((Yv - Ym) / Ys).to(dev) if len(Yv) else None
    closed_idx = torch.tensor([c * action_dim + k for c in range(CHUNK) for k in CLOSED_DIMS], device=dev)
    other_mask = torch.ones(CHUNK * action_dim, dtype=torch.bool, device=dev)
    other_mask[closed_idx] = False
    t_frac_cols = torch.tensor([h * state_dim + (state_dim - 1) for h in range(HISTORY)], device=dev)

    def loss_fn(pred, target):
        l1 = torch.nn.functional.smooth_l1_loss(pred[:, other_mask], target[:, other_mask], beta=0.1)
        bce = torch.nn.functional.binary_cross_entropy_with_logits(pred[:, closed_idx], target[:, closed_idx].clamp(0, 1))
        return l1 + a.closed_weight * bce

    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=2e-4)
    steps_per_epoch = max(1, (len(tx) + a.batch - 1) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=max(1, a.epochs * steps_per_epoch))
    t0 = time.time()
    best, best_state = 1e9, None
    print(f"{len(eps)} episodes, {len(tx)} train / {0 if vx is None else len(vx)} val samples, arch {arch}, device {dev}", flush=True)
    log = []
    for ep in range(a.epochs):
        net.train()
        perm = torch.randperm(len(tx), device=dev)
        tot = 0.0
        for k in range(steps_per_epoch):
            idx = perm[k * a.batch:(k + 1) * a.batch]
            xb = tx[idx] + a.input_noise * torch.randn_like(tx[idx])
            if a.clock_dropout > 0:
                drop = (torch.rand((len(xb), 1), device=dev) < a.clock_dropout).float()
                xb[:, t_frac_cols] = xb[:, t_frac_cols] * (1.0 - drop)
            loss = loss_fn(net(xb), ty[idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            sched.step()
            tot += float(loss.detach())
        if (ep + 1) % max(1, a.epochs // 10) == 0 or ep == a.epochs - 1:
            net.eval()
            with torch.no_grad():
                vl = float(loss_fn(net(vx), vy)) if vx is not None else float("nan")
            log.append({"epoch": ep + 1, "train_l1": tot / steps_per_epoch, "val_l1": vl, "seconds": round(time.time() - t0, 1)})
            print(json.dumps(log[-1]), flush=True)
            if vl < best or vx is None or best_state is None:
                best = vl
                best_state = {k: v.cpu().clone() for k, v in net.state_dict().items()}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": best_state, "norm": {"x_mean": x_mean, "x_std": x_std, "a_mean": a_mean, "a_std": a_std},
                "state_dim": state_dim, "action_dim": action_dim, "chunk": CHUNK, "history": HISTORY, "hidden": a.hidden,
                "arch": arch, "mask_stand": mask_stand, "episodes": len(eps), "log": log, "data": str(a.data)}, out)
    print("saved", out, flush=True)


class Policy:
    """A trained net as a controller: state in, one action out, re-planned at 10 Hz with temporal ensembling (ACT's, the mean over the overlapping chunks, newest first weighted)."""

    def __init__(self, path: str, device: str = "cpu", ensemble_k: float = 0.18):
        import torch
        self.torch = torch
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.state_dim = ck["state_dim"]
        self.arch = ck.get("arch", "legacy")
        self.mask_stand = ck.get("mask_stand", False)
        self.net = build(self.state_dim, ck["action_dim"], ck.get("hidden", HIDDEN), arch=self.arch).to(device).eval()
        self.net.load_state_dict(ck["model"])
        self.device = device
        n = ck["norm"]
        self.x_mean, self.x_std, self.a_mean, self.a_std = (np.asarray(n[k], np.float32) for k in ("x_mean", "x_std", "a_mean", "a_std"))
        self.action_dim = ck["action_dim"]
        self.k = ensemble_k
        self.history: list[np.ndarray] = []
        self.chunks: list[np.ndarray] = []      # newest last; each (CHUNK, action_dim), its first row due now when made

    def reset(self):
        self.history, self.chunks = [], []

    def act(self, state: np.ndarray) -> np.ndarray:
        self.history.append(state)
        S = np.stack(self.history[-(2 * (HISTORY - 1) + 1):])
        x = stack_history(S, len(S) - 1)
        x = mask_spawn_features(x, self.state_dim, self.mask_stand)
        x = np.clip((x - self.x_mean) / self.x_std, -8.0, 8.0)
        with self.torch.no_grad():
            y = self.net(self.torch.from_numpy(x[None]).to(self.device))[0].cpu().numpy()
        chunk = y.reshape(CHUNK, self.action_dim) * self.a_std + self.a_mean
        for k in CLOSED_DIMS:
            chunk[:, k] = 1.0 / (1.0 + np.exp(-np.clip(chunk[:, k], -20.0, 20.0)))
        self.chunks.append(chunk)
        self.chunks = self.chunks[-CHUNK:]
        rows, weights = [], []
        for age, c in enumerate(reversed(self.chunks)):
            rows.append(c[age])
            weights.append(np.exp(-self.k * age))
        w = np.array(weights)[:, None]
        return (np.stack(rows) * w).sum(0) / w.sum()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--hidden", type=int, default=HIDDEN)
    ap.add_argument("--input-noise", type=float, default=0.02)
    ap.add_argument("--clock-dropout", type=float, default=0.65, help="drop t_frac during training so policy reacts to state instead of time")
    ap.add_argument("--keep-stand", action="store_true", help="keep spawn-relative stand.{x,y,syaw,cyaw} unmasked")
    ap.add_argument("--arch", choices=["resmlp", "legacy"], default="resmlp")
    ap.add_argument("--closed-weight", type=float, default=0.5)
    ap.add_argument("--device", default="auto")
    train(ap.parse_args())


if __name__ == "__main__":
    main()
