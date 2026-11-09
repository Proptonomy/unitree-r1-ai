"""Behaviour cloning on state: an MLP that sees the state (observe.py) and a little of its own recent past, and predicts the next chunk of actions, L1 loss, as policy_bc.py does on images.

    python avp/training/train_bc.py --data <dataset folder of one task> --out <file>.pt [--epochs 300] [--device cuda]

Needs torch and pyarrow only, not MuJoCo, so it can run on the PC: its files are copied beside it. Prints train and validation L1, in normalized action units: that says the net fits the data and nothing about
whether the policy does the task. Only evaluate.py says that.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

CHUNK = 12          # 1.2 s at 10 Hz
CLOSED_DIMS = (9, 19)   # observe.py's action: on or off, cross-entropy; the rest L1
HISTORY = 3         # state rows given: now, 0.2 s ago, 0.4 s ago
HIDDEN = 1024


def stack_history(S: np.ndarray, i: int) -> np.ndarray:
    return np.concatenate([S[max(0, i - 2 * k)] for k in range(HISTORY)])


def build(state_dim: int, action_dim: int, hidden: int = HIDDEN, dropout: float = 0.1):
    import torch.nn as nn
    in_dim = state_dim * HISTORY
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, CHUNK * action_dim))


def pack_npz(root: Path, out: Path) -> Path:
    """A dataset folder to one small file for a machine with no pyarrow: state, action and split per episode."""
    eps = read_dataset(root)
    np.savez_compressed(out, n=len(eps), **{f"s{i}": e[0] for i, e in enumerate(eps)}, **{f"a{i}": e[1] for i, e in enumerate(eps)}, split=np.array([e[2] for e in eps]))
    return out


def read_dataset(root: Path):
    root = Path(root)
    if root.suffix == ".npz":
        z = np.load(root)
        return [(z[f"s{i}"], z[f"a{i}"], str(z["split"][i])) for i in range(int(z["n"]))]
    import pyarrow.parquet as pq
    eps = []
    for line in (root / "meta/episodes.jsonl").read_text().splitlines():
        e = json.loads(line)
        t = pq.read_table(root / "data/chunk-000" / f"episode_{e['episode_index']:06d}.parquet", columns=["observation.state", "action"])
        eps.append((np.array(t["observation.state"].to_pylist(), np.float32), np.array(t["action"].to_pylist(), np.float32), e["split"]))
    return eps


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
    X, Y = make_samples(eps, "train")
    Xv, Yv = make_samples(eps, "val")
    x_mean, x_std = X.mean(0), X.std(0) + 1e-3
    action_dim = eps[0][1].shape[1]
    A0 = Y.reshape(-1, action_dim)
    a_mean, a_std = A0.mean(0), A0.std(0) + 1e-3
    for k in CLOSED_DIMS:
        a_mean[k], a_std[k] = 0.0, 1.0
    Ym, Ys = np.tile(a_mean, CHUNK), np.tile(a_std, CHUNK)
    dev = a.device if a.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    net = build(eps[0][0].shape[1], action_dim, a.hidden).to(dev)
    tx = torch.from_numpy((X - x_mean) / x_std).to(dev)
    ty = torch.from_numpy((Y - Ym) / Ys).to(dev)
    vx = torch.from_numpy((Xv - x_mean) / x_std).to(dev) if len(Xv) else None
    vy = torch.from_numpy((Yv - Ym) / Ys).to(dev) if len(Yv) else None
    closed_idx = torch.tensor([c * action_dim + k for c in range(CHUNK) for k in CLOSED_DIMS], device=dev)
    other_mask = torch.ones(CHUNK * action_dim, dtype=torch.bool, device=dev)
    other_mask[closed_idx] = False

    def loss_fn(pred, target):
        l1 = torch.nn.functional.l1_loss(pred[:, other_mask], target[:, other_mask])
        bce = torch.nn.functional.binary_cross_entropy_with_logits(pred[:, closed_idx], target[:, closed_idx].clamp(0, 1))
        return l1 + a.closed_weight * bce

    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    steps_per_epoch = max(1, len(tx) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * steps_per_epoch)
    t0 = time.time()
    best, best_state = 1e9, None
    print(f"{len(eps)} episodes, {len(tx)} train / {0 if vx is None else len(vx)} val samples, device {dev}", flush=True)
    log = []
    for ep in range(a.epochs):
        net.train()
        perm = torch.randperm(len(tx), device=dev)
        tot = 0.0
        for k in range(steps_per_epoch):
            idx = perm[k * a.batch:(k + 1) * a.batch]
            noise = a.input_noise * torch.randn_like(tx[idx])
            loss = loss_fn(net(tx[idx] + noise), ty[idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            sched.step()
            tot += float(loss)
        if (ep + 1) % max(1, a.epochs // 10) == 0 or ep == a.epochs - 1:
            net.eval()
            with torch.no_grad():
                vl = float(loss_fn(net(vx), vy)) if vx is not None else float("nan")
            log.append({"epoch": ep + 1, "train_l1": tot / steps_per_epoch, "val_l1": vl, "seconds": round(time.time() - t0, 1)})
            print(json.dumps(log[-1]), flush=True)
            if vl < best or vx is None:
                best = vl
                best_state = {k: v.cpu().clone() for k, v in net.state_dict().items()}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": best_state, "norm": {"x_mean": x_mean, "x_std": x_std, "a_mean": a_mean, "a_std": a_std}, "state_dim": eps[0][0].shape[1], "action_dim": action_dim, "chunk": CHUNK, "history": HISTORY, "hidden": a.hidden,
                "episodes": len(eps), "log": log, "data": str(a.data)}, out)
    print("saved", out, flush=True)


class Policy:
    """A trained net as a controller: state in, one action out, re-planned at 10 Hz with temporal ensembling (ACT's, the mean over the overlapping chunks, newest first weighted)."""

    def __init__(self, path: str, device: str = "cpu", ensemble_k: float = 0.15):
        import torch
        self.torch = torch
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.net = build(ck["state_dim"], ck["action_dim"], ck.get("hidden", HIDDEN)).to(device).eval()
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
        x = (x - self.x_mean) / self.x_std
        with self.torch.no_grad():
            y = self.net(self.torch.from_numpy(x[None]).to(self.device))[0].cpu().numpy()
        chunk = y.reshape(CHUNK, self.action_dim) * self.a_std + self.a_mean
        for k in CLOSED_DIMS:
            chunk[:, k] = 1.0 / (1.0 + np.exp(-chunk[:, k]))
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
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--hidden", type=int, default=HIDDEN)
    ap.add_argument("--input-noise", type=float, default=0.02)
    ap.add_argument("--closed-weight", type=float, default=0.5)
    ap.add_argument("--device", default="auto")
    train(ap.parse_args())


if __name__ == "__main__":
    main()
