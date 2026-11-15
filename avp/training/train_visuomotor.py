"""Sensor-honest RGB head-camera + proprioception visuomotor policy for the walking dynamic Unitree G1 (`avp/training/`).

Unlike `train_bc.py` (which reads privileged MuJoCo `d.xpos` object coordinates), this model sees ONLY signals a real G1 has onboard:
  1) `ego_rgb` (128x128 RGB from `EgoCamera` mounted on `torso_link` at the D435i head position, pitched 24 deg downward),
     encoded with ResNet-18 + 2D Spatial Softmax (`SpatialSoftmax2d`) so sub-centimetre object/cloth coordinates survive pooling;
  2) `proprio` (34 onboard numbers: `base.z`, `gravity.xyz`, `vel.{x,y,wz}`, 14 arm joints, 3 waist joints, FK grasp sites,
     tactile `holding.{left,right}`, and commanded `closed.{left,right}` — ZERO ground-truth object, crumb, sheet or target XYZ).

Commands the exact same 24-D `PolicyInput` action chunks (`CHUNK = 12` at 10 Hz) with ACT temporal ensembling.

    # 1) Render ego-camera dataset from existing passed recordings:
    sim/household/.venv/bin/python avp/training/train_visuomotor.py export \\
        ~/.cache/r1ai/avp_training/real/demos/recordings ~/.cache/r1ai/avp_training/v3/demos/recordings \\
        --task rubbish_to_bin --max-episodes 140 --out ~/.cache/r1ai/avp_training/hotel_v4/vis_ds/rubbish_to_bin.npz

    # 2) Train Spatial-Softmax ResNet-18 visuomotor policy on Apple M5 MPS / CUDA:
    sim/household/.venv/bin/python avp/training/train_visuomotor.py train \\
        --data ~/.cache/r1ai/avp_training/hotel_v4/vis_ds/rubbish_to_bin.npz \\
        --out ~/.cache/r1ai/avp_training/hotel_v4/vis_pol/rubbish_to_bin.pt --epochs 22

    # 3) Evaluate closed-loop on held-out seeds 9000..9020 under R1AI_REALISM=all (zero privileged state!):
    R1AI_REALISM=all sim/household/.venv/bin/python avp/training/train_visuomotor.py eval \\
        --policy ~/.cache/r1ai/avp_training/hotel_v4/vis_pol/rubbish_to_bin.pt --task rubbish_to_bin --seeds 9000:9020
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("R1AI_G1_POLICY", "groot")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import autonomy_eval as AE  # noqa: E402
import export as EX  # noqa: E402
import observe as O  # noqa: E402
import recording as R  # noqa: E402

IMG_SIZE = 128
CHUNK = 12
CLOSED_DIMS = (9, 19)
PROPRIO_DIM = 34        # base.z(1) + grav(3) + vel(3) + arm_q(14) + waist_q(3) + fk_grasp(6) + holding(2) + closed(2)


def pick_device(requested: str = "auto") -> str:
    import torch
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class ProprioObserver:
    """Strictly onboard proprioception & tactile state (34 floats): zero world/object coordinates."""

    def __init__(self, m: mujoco.MjModel):
        from g1 import MOTORS
        jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)  # noqa: E731
        root = jid("floating_base_joint")
        self.root_q, self.root_v = m.jnt_qposadr[root], m.jnt_dofadr[root]
        self.arm_q = np.array([m.jnt_qposadr[jid(n + "_joint")] for n in MOTORS[15:]])
        self.waist_q = np.array([m.jnt_qposadr[jid(n + "_joint")] for n in MOTORS[12:15]])
        self.site = {s: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"{s}_grasp") for s in O.SIDES}

    def state(self, d: mujoco.MjData, holding: dict, closed: dict) -> np.ndarray:
        q, v = self.root_q, self.root_v
        base = d.qpos[q:q + 3]
        w, x, y, z = d.qpos[q + 3:q + 7]
        yaw = float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
        c, s = np.cos(yaw), np.sin(yaw)
        Rt = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]])
        grav = np.array([2 * (x * z - w * y) * -1, 2 * (y * z + w * x) * -1, -(1 - 2 * (x * x + y * y))])
        vw = d.qvel[v:v + 2]
        vb = np.array([c * vw[0] + s * vw[1], -s * vw[0] + c * vw[1]])
        rel = lambda p: Rt @ (p - [base[0], base[1], 0.0])  # noqa: E731
        parts = [
            [base[2]], grav, vb, [d.qvel[v + 5]],
            d.qpos[self.arm_q], d.qpos[self.waist_q],
            rel(d.site_xpos[self.site["left"]]), rel(d.site_xpos[self.site["right"]]),
            [float(holding.get(side) not in (None, "nothing")) for side in O.SIDES],
            [float(closed.get(side, 0.0)) for side in O.SIDES],
        ]
        out = np.concatenate(parts).astype(np.float32)
        assert len(out) == PROPRIO_DIM, len(out)
        return out


def build_visuomotor(proprio_dim: int = PROPRIO_DIM, action_dim: int = O.ACTION_DIM, pretrained: bool = True):
    import torch
    import torch.nn as nn
    import torchvision

    class SpatialSoftmax2d(nn.Module):
        def __init__(self, channels: int):
            super().__init__()
            self.log_temp = nn.Parameter(torch.zeros(1, channels, 1))

        def forward(self, feat):
            b, c, h, w = feat.shape
            flat = feat.reshape(b, c, h * w) * self.log_temp.exp().clamp(0.1, 20.0)
            prob = torch.softmax(flat, dim=-1)
            ys = torch.linspace(-1.0, 1.0, h, device=feat.device).view(h, 1).expand(h, w).reshape(1, 1, h * w)
            xs = torch.linspace(-1.0, 1.0, w, device=feat.device).view(1, w).expand(h, w).reshape(1, 1, h * w)
            ex = (prob * xs).sum(dim=-1)
            ey = (prob * ys).sum(dim=-1)
            return torch.cat([ex, ey, feat.mean(dim=(-2, -1))], dim=-1)

    class ResBlock(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.net = nn.Sequential(
                nn.LayerNorm(dim), nn.GELU(), nn.Linear(dim, dim),
                nn.LayerNorm(dim), nn.GELU(), nn.Dropout(0.1), nn.Linear(dim, dim),
            )

        def forward(self, x):
            return x + self.net(x)

    class VisuomotorNet(nn.Module):
        def __init__(self):
            super().__init__()
            net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT if pretrained else None)
            self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2, net.layer3, net.layer4)
            self.spatial = SpatialSoftmax2d(512)
            self.prop = nn.Sequential(nn.Linear(proprio_dim, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, 256), nn.GELU())
            self.fuse = nn.Sequential(nn.Linear(512 * 3 + 256, 768), ResBlock(768), ResBlock(768), nn.LayerNorm(768), nn.GELU(), nn.Linear(768, CHUNK * action_dim))
            self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        def forward(self, img, prop):
            x = img.permute(0, 3, 1, 2).float() / 255.0
            x = (x - self.img_mean) / self.img_std
            vis = self.spatial(self.stem(x))
            return self.fuse(torch.cat([vis, self.prop(prop)], dim=1)).view(-1, CHUNK, action_dim)

    return VisuomotorNet()


def export_vis(a):
    roots = [Path(r).expanduser() for r in a.recordings]
    folders = [f for root in roots for w in (R.WORLD_SYNTHETIC, "apartment_train") for f in R.find(root / w / a.task)]
    good = []
    for f in folders:
        meta = json.loads((f / "meta.json").read_text())
        if not meta.get("success") or meta.get("person") in EX.NOT_DATA or meta.get("seed") in EX.HELDOUT or meta.get("robot") != "g1":
            continue
        if float(meta.get("assist_seconds", 0.0)) > EX.MAX_ASSIST * float(meta["seconds"]):
            continue
        good.append((int(meta["seed"]), f))
    good.sort(key=lambda x: (x[0], str(x[1])))
    if len(good) > a.max_episodes:
        # Prefer newest (realism-enabled) recordings first, then fill from earlier demos
        good = good[-a.max_episodes:]
    imgs_all, props_all, acts_all, ep_bounds, splits = [], [], [], [], []
    seeds = sorted({s for s, _ in good})
    val_seeds = {s for s in seeds if s % 8 == 0}
    t0 = time.time()
    for idx_ep, (seed, f) in enumerate(good):
        rec = R.Recording(f)
        m = R.model_of(rec.meta)
        tspec = rec.meta["task_spec"]
        if tspec.get("moved") and "offset" in tspec["moved"]:
            dx_m, dy_m = tspec["moved"]["offset"]
            by_nm = {p["name"]: p for p in tspec["props"]}
            for bnm in tspec["moved"]["bodies"]:
                bid = m.body(bnm).id
                if bnm in by_nm:
                    m.body_pos[bid][:2] = (by_nm[bnm]["pos"][0] + dx_m, by_nm[bnm]["pos"][1] + dy_m)
        d = mujoco.MjData(m)
        ego = AE.get_ego_camera(m, IMG_SIZE)
        pobs = ProprioObserver(m)
        first = int(float(rec.meta["result"].get("takeover_s", 0.0)) / 0.02)
        first += (-first) % O.EVERY
        rows = range(first, len(rec.frames), O.EVERY)
        if len(rows) < 6:
            continue
        closed = {s: rec.col(f"closed.{s}") for s in O.SIDES}
        cr = rec.col("crouch")
        cmd = rec.block("base_cmd")
        wt = {s: rec.block(f"wrist_target.{s}.") for s in O.SIDES}
        ep_im, ep_p, ep_a = [], [], []
        for i in rows:
            d.qpos[:], d.qvel[:] = rec.qpos(i), rec.qvel(i)
            # Re-place randomized start props (`starts`) in freejoints are already in qpos!
            mujoco.mj_forward(m, d)
            ep_im.append(ego.render(d, 0.0))
            ep_p.append(pobs.state(d, rec.holding(i), {s: float(closed[s][i]) for s in O.SIDES}))
            wrists = {s: (wt[s][i, :3], O.quat_to_mat(wt[s][i, 3:7])) for s in O.SIDES}
            ep_a.append(O.action_from_targets(wrists, {s: closed[s][i] for s in O.SIDES}, cr[i], cmd[i]))
        start_f = sum(len(x) for x in props_all)
        imgs_all.append(np.stack(ep_im))
        props_all.append(np.stack(ep_p))
        acts_all.append(np.stack(ep_a))
        ep_bounds.append((start_f, start_f + len(ep_p)))
        splits.append("val" if seed in val_seeds else "train")
        if (idx_ep + 1) % 20 == 0 or idx_ep + 1 == len(good):
            print(f"rendered {idx_ep + 1}/{len(good)} episodes ({sum(len(x) for x in props_all)} frames) in {time.time() - t0:.1f}s", flush=True)
    out = Path(a.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        images=np.concatenate(imgs_all, axis=0),
        proprio=np.concatenate(props_all, axis=0),
        actions=np.concatenate(acts_all, axis=0),
        bounds=np.asarray(ep_bounds, np.int64),
        splits=np.asarray(splits),
        task=a.task,
    )
    print("saved visuomotor dataset:", out, flush=True)


def train_vis(a):
    import torch
    import torch.nn.functional as F

    z = np.load(Path(a.data).expanduser())
    images, proprio, actions, bounds, splits = z["images"], z["proprio"], z["actions"], z["bounds"], z["splits"]
    tr_idx, val_idx = [], []
    for (lo, hi), sp in zip(bounds, splits):
        target_list = val_idx if str(sp) == "val" else tr_idx
        for t in range(int(lo), int(hi)):
            chunk_idx = np.minimum(np.arange(t, t + CHUNK), int(hi) - 1)
            target_list.append((t, chunk_idx))
    tr_p = proprio[[t for t, _ in tr_idx]]
    p_mean = tr_p.mean(0)
    p_std = np.maximum(tr_p.std(0), 0.03).astype(np.float32)
    tr_a = actions[[t for t, _ in tr_idx]]
    a_mean = tr_a.mean(0)
    a_std = np.maximum(tr_a.std(0), 0.02).astype(np.float32)
    for k in CLOSED_DIMS:
        a_mean[k], a_std[k] = 0.0, 1.0

    dev = pick_device(a.device)
    model = build_visuomotor(PROPRIO_DIM, O.ACTION_DIM, pretrained=True).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = max(1, (len(tr_idx) + a.batch - 1) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=max(1, a.epochs * steps))
    pm, ps = torch.tensor(p_mean, device=dev), torch.tensor(p_std, device=dev)
    am, ast = torch.tensor(a_mean, device=dev), torch.tensor(a_std, device=dev)
    cont_mask = torch.ones(O.ACTION_DIM, dtype=torch.bool, device=dev)
    for k in CLOSED_DIMS:
        cont_mask[k] = False

    def make_batch(items, train_mode: bool):
        im = torch.from_numpy(images[[t for t, _ in items]]).to(dev)
        pr = (torch.from_numpy(proprio[[t for t, _ in items]]).to(dev) - pm) / ps
        ac = (torch.from_numpy(np.stack([actions[ci] for _, ci in items])).to(dev) - am) / ast
        if train_mode:
            gain = torch.empty(len(im), 1, 1, 3, device=dev).uniform_(0.85, 1.15)
            bias = torch.empty(len(im), 1, 1, 1, device=dev).uniform_(-10.0, 10.0)
            im = (im.float() * gain + bias).clamp(0, 255).to(torch.uint8)
            pr = pr + 0.015 * torch.randn_like(pr)
        return im, pr, ac

    def loss_fn(pred, target):
        l1 = F.smooth_l1_loss(pred[:, :, cont_mask], target[:, :, cont_mask], beta=0.1)
        bce = F.binary_cross_entropy_with_logits(pred[:, :, list(CLOSED_DIMS)], target[:, :, list(CLOSED_DIMS)].clamp(0, 1))
        return l1 + 0.4 * bce

    rng = np.random.default_rng(0)
    best_val, best_state = float("inf"), None
    t0 = time.time()
    print(f"visuomotor train: {len(bounds)} episodes, {len(tr_idx)} train / {len(val_idx)} val frames, device {dev}", flush=True)
    for ep in range(a.epochs):
        model.train()
        order = rng.permutation(len(tr_idx))
        tot = 0.0
        for k in range(0, len(order), a.batch):
            sub = [tr_idx[i] for i in order[k:k + a.batch]]
            im, pr, ac = make_batch(sub, True)
            loss = loss_fn(model(im, pr), ac)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); sched.step()
            tot += float(loss.detach()) * len(im)
        model.eval()
        with torch.no_grad():
            vtot = 0.0
            for k in range(0, len(val_idx), a.batch):
                sub = val_idx[k:k + a.batch]
                im, pr, ac = make_batch(sub, False)
                vtot += float(loss_fn(model(im, pr), ac)) * len(im)
            vl = vtot / max(1, len(val_idx))
        if vl <= best_val or best_state is None:
            best_val = vl
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if (ep + 1) % max(1, a.epochs // 6) == 0 or ep == a.epochs - 1:
            print(json.dumps({"epoch": ep + 1, "train": round(tot / len(tr_idx), 4), "val": round(vl, 4), "best": round(best_val, 4), "s": round(time.time() - t0, 1)}), flush=True)
    out = Path(a.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": best_state,
        "norm": {"p_mean": p_mean, "p_std": p_std, "a_mean": a_mean, "a_std": a_std},
        "proprio_dim": PROPRIO_DIM,
        "action_dim": O.ACTION_DIM,
        "img_size": IMG_SIZE,
        "chunk": CHUNK,
        "sensor_contract": "ego_rgb_128 + proprio_34 (zero privileged world coordinates)",
    }, out)
    print("saved visuomotor checkpoint:", out, flush=True)


class VisuomotorPolicy:
    def __init__(self, path: str, device: str = "cpu", ensemble_k: float = 0.18):
        import torch
        self.torch = torch
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.device = device
        self.net = build_visuomotor(ck["proprio_dim"], ck["action_dim"], pretrained=False).to(device).eval()
        self.net.load_state_dict(ck["model"])
        n = ck["norm"]
        self.p_mean, self.p_std, self.a_mean, self.a_std = (np.asarray(n[k], np.float32) for k in ("p_mean", "p_std", "a_mean", "a_std"))
        self.k = ensemble_k
        self.chunks: list[np.ndarray] = []

    def reset(self):
        self.chunks = []

    def act(self, img: np.ndarray, proprio: np.ndarray) -> np.ndarray:
        p = np.clip((proprio - self.p_mean) / self.p_std, -8.0, 8.0)
        with self.torch.no_grad():
            y = self.net(self.torch.from_numpy(img[None]).to(self.device), self.torch.from_numpy(p[None]).to(self.device))[0].cpu().numpy()
        chunk = y * self.a_std + self.a_mean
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


class VisuomotorDriver:
    """Drives the walking G1 using ONLY ego RGB camera + 34-D proprioception."""
    source = "policy"
    wait_for_time = True

    def __init__(self, mirror, policy: VisuomotorPolicy):
        import scene as Sc
        self.m = mirror
        self.ego = AE.get_ego_camera(mirror.m, IMG_SIZE)
        self.pobs = ProprioObserver(mirror.m)
        self.pi = Sc.PolicyInput(mirror)
        self.policy = policy
        self.policy.reset()
        self.ticks = 0
        self.done = False
        self.events = []
        g = mirror.map.g
        self.pi.set({s: Sc.rest_wrist(s, g) for s in Sc.SIDES}, {s: 0.0 for s in Sc.SIDES}, 0.0, [0.0, 0.0, 0.0])

    def next_input(self):
        if self.ticks % O.EVERY == 0:
            img = self.ego.render(self.m.d, 0.0)
            pr = self.pobs.state(self.m.d, self.m.hands.holding, self.pi.closed)
            a = self.policy.act(img, pr)
            wrists, closed, crouch, cmd = O.targets_from_action(a)
            for side in closed:
                closed[side] = 1.0 if closed[side] > 0.5 else 0.0
            cmd = cmd.copy()
            if float(abs(cmd).max()) < 0.04:
                cmd[:] = 0.0
            self.pi.set(wrists, closed, crouch, cmd)
        self.ticks += 1
        return self.pi.HEAD, self.pi.NO_HANDS


_vis_cache = {}


def _eval_one(job: dict) -> dict:
    import evaluate as EV
    import play as PL
    import tasks as T
    task = T.synthetic_by_id()[job["task"]]
    if job["who"] == "visuomotor":
        if job["policy"] not in _vis_cache:
            _vis_cache[job["policy"]] = VisuomotorPolicy(job["policy"], device="cpu")
        pol = _vis_cache[job["policy"]]
        return PL.Attempt(task, job["seed"], lambda m, s: VisuomotorDriver(m, pol), "visuomotor").run()
    if job["who"] == "replay":
        if job["data"] not in _vis_cache:
            z = np.load(job["data"])
            _vis_cache[job["data"]] = [z["actions"][lo:hi] for lo, hi in z["bounds"]]
        eps = _vis_cache[job["data"]]
        pick = eps[job["seed"] % len(eps)]
        return PL.Attempt(task, job["seed"], lambda m, s: EV.ReplayDriver(m, pick, s), "replay").run()
    raise ValueError(job["who"])


def eval_vis(a):
    import collect as C
    import evaluate as EV
    seeds = C.parse_seeds(a.seeds)
    whos = a.who.split(",")
    jobs = [{"task": a.task, "seed": s, "who": w, "policy": str(Path(a.policy).expanduser()), "data": str(Path(a.data).expanduser()) if a.data else ""}
            for w in whos for s in seeds]
    ctx = mp.get_context("spawn")
    rows = []
    t0 = time.time()
    with ctx.Pool(a.workers) as pool:
        for r in pool.imap_unordered(_eval_one, jobs, chunksize=1):
            rows.append(r)
            if len(rows) % max(1, len(jobs) // 8) == 0 or len(rows) == len(jobs):
                print(f"{len(rows)}/{len(jobs)} in {time.time() - t0:.0f}s", flush=True)
    txt = EV.table(rows)
    print(txt)
    if a.out:
        out = Path(a.out).expanduser()
        out.mkdir(parents=True, exist_ok=True)
        (out / "summary.txt").write_text(txt + "\n")
        (out / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    ex = sub.add_parser("export")
    ex.add_argument("recordings", nargs="+")
    ex.add_argument("--task", required=True)
    ex.add_argument("--max-episodes", type=int, default=140)
    ex.add_argument("--out", required=True)

    tr = sub.add_parser("train")
    tr.add_argument("--data", required=True)
    tr.add_argument("--out", required=True)
    tr.add_argument("--epochs", type=int, default=22)
    tr.add_argument("--batch", type=int, default=128)
    tr.add_argument("--lr", type=float, default=3e-4)
    tr.add_argument("--device", default="auto")

    ev = sub.add_parser("eval")
    ev.add_argument("--policy", required=True)
    ev.add_argument("--data", default="", help="for blind replay comparison")
    ev.add_argument("--task", required=True)
    ev.add_argument("--seeds", default="9000:9020")
    ev.add_argument("--who", default="visuomotor,replay")
    ev.add_argument("--workers", type=int, default=5)
    ev.add_argument("--out", default="")

    a = ap.parse_args()
    if a.cmd == "export":
        export_vis(a)
    elif a.cmd == "train":
        train_vis(a)
    elif a.cmd == "eval":
        eval_vis(a)


if __name__ == "__main__":
    main()
