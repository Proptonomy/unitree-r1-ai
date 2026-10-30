"""Score the robot's depth models against the Framdrift LiDAR scan (Njål's map frame, robot/ outputs).

1. crop the map around the hint and level it on the local floor (the raw scan's floor drifts 10-14 cm across the floor)
2. per model: robot points (floor frame) -> search x, y, heading AND scale near the hint -> ICP (point-to-plane)
3. reference pose = the NPU model's alignment; ray-cast the TSDF mesh from that camera -> LiDAR z-depth per pixel
4. per model: metric error (raw), scale error (median ratio), shape error (after one scale), by distance

usage: real_eval.py <hint x> <hint y> <look-at x> <look-at y>
"""
import json, math, sys
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image

sys.argv, ARGS = ["x"], sys.argv[1:]
import lidar_eval as L  # noqa: E402

ROOT = Path(__file__).parent
OUT = ROOT / "lidar" / "real"
OUT.mkdir(parents=True, exist_ok=True)
MODELS = ["npu_fp16", "mac_onnx600", "moge2_vits_fov", "moge2_vitb_fov", "moge2_vitl_fov", "depthpro", "da2_metric_raw"]
LABELS = {"npu_fp16": "MoGe-2 ViT-S, robot NPU FP16", "mac_onnx600": "MoGe-2 ViT-S 600 tokens, Mac ONNX",
          "moge2_vits_fov": "MoGe-2 ViT-S, Mac full", "moge2_vitb_fov": "MoGe-2 ViT-B, Mac", "moge2_vitl_fov": "MoGe-2 ViT-L, Mac",
          "depthpro": "Depth Pro, Mac", "da2_metric_raw": "Depth Anything V2 Small, Mac"}


def level_frame(P, c, r=2.5):
    """Rigid transform that puts the local floor (around c) at z = 0 with +z up."""
    near = P[np.hypot(P[:, 0] - c[0], P[:, 1] - c[1]) < r]
    lo = np.percentile(near[:, 2], 3)
    band = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(near[np.abs(near[:, 2] - lo) < 0.08]))
    (a, b, cc, d), inl = band.segment_plane(0.015, 3, 1000)
    n = np.array([a, b, cc]); n = n if n[2] > 0 else -n
    v = np.cross(n, [0, 0, 1.0]); s = np.linalg.norm(v)
    R = np.eye(3)
    if s > 1e-9:
        k = v / s; ang = math.asin(min(1.0, s))
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        R = np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K
    q = np.asarray(band.points)[inl] @ R.T
    T = np.eye(4); T[:3, :3] = R; T[2, 3] = -np.median(q[:, 2])
    return T, float(np.degrees(np.arccos(min(1.0, n[2]))))


def align(region, Pf, hint, scales):
    """Coarse: scales 0.80-1.20 by 0.05, 10 cm, 5 deg near the hint. Fine: +-0.04 by 0.01 around the best,
    2.5 cm and 1 deg around that pose. Then ICP (point-to-plane)."""
    best = None
    for s in np.arange(0.80, 1.201, 0.05):
        init, share = L.search_pose(region, Pf * s, hint, radius=0.8, step=0.10, yaw_step_deg=5)
        if best is None or share > best[0]:
            best = (share, s, init)
    _, s0, i0 = best
    for s in np.arange(s0 - 0.04, s0 + 0.0401, 0.01):
        init, share = L.search_pose(region, Pf * s, (i0[0], i0[1], math.degrees(i0[2])), radius=0.15, step=0.025, yaw_step_deg=1, yaw_window=6)
        if share > best[0]:
            best = (share, s, init)
    share, s, init = best
    T, fit, rmse = L.icp(region, Pf * s, init)
    return {"scale": s, "share": share, "T": T, "fitness": fit, "rmse": rmse,
            "x": T[0, 3], "y": T[1, 3], "yaw": math.degrees(math.atan2(T[1, 0], T[0, 0])) % 360}


def raycast(mesh_t, Tw, W, H, f):
    v, u = np.mgrid[0:H, 0:W]
    d = np.stack([(u + 0.5 - W / 2) / f, (v + 0.5 - H / 2) / f, np.ones_like(u, float)], -1).reshape(-1, 3)
    dw = d @ Tw[:3, :3].T
    o = np.broadcast_to(Tw[:3, 3], dw.shape)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(mesh_t)
    rays = o3d.core.Tensor(np.concatenate([o, dw], 1).astype(np.float32))
    t = scene.cast_rays(rays)["t_hit"].numpy().reshape(H, W)  # unit = direction length -> z-depth (dir has z = 1)
    t[~np.isfinite(t)] = np.nan
    return t


def turbo(x):
    x = np.clip(x, 0, 1)[..., None]
    c = np.array([[0.13572138, 4.61539260, -42.66032258, 132.13108234, -152.94239396, 59.28637943],
                  [0.09140261, 2.19418839, 4.84296658, -14.18503333, 4.27729857, 2.82956604],
                  [0.10667330, 12.64194608, -60.58204836, 110.36276771, -89.90310912, 27.34824973]])
    p = np.stack([x ** i for i in range(6)], -1)[..., 0, :]
    return (np.clip(p @ c.T, 0, 1) * 255).astype(np.uint8)


def depth_png(d, path, valid):
    img = turbo((1 / np.clip(d, 0.4, 8) - 1 / 8) / (1 / 0.4 - 1 / 8))
    img[~(valid & np.isfinite(d))] = (40, 40, 46)
    Image.fromarray(img).save(path)


def err_png(e, path, valid):
    """|relative error|: 0 % white -> 10 % amber -> >=30 % red; grey where no LiDAR depth."""
    x = np.clip(np.nan_to_num(e, nan=0) / 0.30, 0, 1)
    img = np.stack([255 - x * 30, 255 - x * 190, 255 - x * 230], -1).astype(np.uint8)
    img[~valid] = (60, 60, 66)
    Image.fromarray(img).save(path)


def main():
    hx, hy, lx, ly = map(float, ARGS[:4])
    yaw_hint = math.degrees(math.atan2(ly - hy, lx - hx)) % 360
    P = np.asarray(o3d.io.read_point_cloud(str(ROOT / "scan/robot/points.ply")).points)
    Tl, floor_tilt = level_frame(P, (hx, hy))
    crop = np.hypot(P[:, 0] - hx, P[:, 1] - hy) < 7
    region = P[crop] @ Tl[:3, :3].T + Tl[:3, 3]
    mesh = o3d.io.read_triangle_mesh(str(ROOT / "scan/robot/mesh.ply"))
    V = np.asarray(mesh.vertices) @ Tl[:3, :3].T + Tl[:3, 3]
    mesh.vertices = o3d.utility.Vector3dVector(V)
    keep = np.hypot(V[:, 0] - hx, V[:, 1] - hy) < 9
    mesh.remove_vertices_by_mask(~keep)
    mesh_t = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
    report = {"hint": {"x": hx, "y": hy, "yaw_deg": round(yaw_hint, 1)}, "local_floor_tilt_deg": round(floor_tilt, 2), "poses": {}, "models": {}}
    scales = np.arange(0.80, 1.201, 0.025)
    frame = ROOT / "robot/run2/frame.jpg"
    poses = {}
    for k in MODELS:
        Pf, C, cam, ok, _ = L.robot_points(frame, ROOT / f"lidar/real_{k}.npy")
        a = align(region, Pf, (hx, hy, yaw_hint), scales)
        a["cam"] = cam
        poses[k] = a
        report["poses"][k] = {"x": round(a["x"], 3), "y": round(a["y"], 3), "yaw_deg": round(a["yaw"], 2), "scale": round(a["scale"], 3),
                              "search_share": round(a["share"], 3), "icp_fitness": round(a["fitness"], 3), "icp_rmse_m": round(a["rmse"], 3),
                              "camera_height_m": round(cam["height_m"] * a["scale"] + a["T"][2, 3], 3)}
        print(k, report["poses"][k], flush=True)
    ref = poses["npu_fp16"]
    Tcam = np.eye(4); Tcam[:3, :3] = np.array(ref["cam"]["R_cam_to_floor"]); Tcam[:3, 3] = [0, 0, ref["cam"]["height_m"] * ref["scale"]]
    Tw = ref["T"] @ Tcam
    W, H, f = ref["cam"]["pin"]
    lid = raycast(mesh_t, Tw, W, H, f)
    rect_ok = np.asarray(Image.open(ROOT / "lidar/real_rect.jpg").convert("L")) > 0
    valid = rect_ok & np.isfinite(lid) & (lid > 0.2) & (lid < 8)
    np.save(OUT / "lidar_depth.npy", lid.astype(np.float32))
    depth_png(lid, OUT / "lidar.png", valid)
    Image.open(ROOT / "lidar/real_rect.jpg").save(OUT / "rgb.jpg")
    for k in MODELS:
        d = np.load(ROOT / f"lidar/real_{k}.npy").astype(np.float64)
        m = valid & np.isfinite(d) & (d > 0)
        p, r = d[m], lid[m]
        ratio = float(np.median(p / r))
        q = p / ratio
        rel = np.abs(q - r) / r
        e = {"label": LABELS[k], "pixels": int(m.sum()), "coverage": round(float(m.sum() / valid.sum()), 3),
             "absrel_metric": round(float(np.mean(np.abs(p - r) / r)), 4), "scale_ratio": round(ratio, 3),
             "absrel_shape": round(float(np.mean(rel)), 4), "delta1_shape": round(float(np.mean(np.maximum(q / r, r / q) < 1.25)), 4),
             "within_5cm_at_2m_equiv": round(float(np.mean(rel < 0.025)), 3), "by_range_shape": {}}
        for lo, hi in ((0.2, 1), (1, 2), (2, 3), (3, 5), (5, 8)):
            mm = (r >= lo) & (r < hi)
            if mm.sum() > 200:
                e["by_range_shape"][f"{lo}-{hi} m"] = {"absrel": round(float(np.mean(rel[mm])), 4), "share": round(float(mm.mean()), 3)}
        report["models"][k] = e
        full = np.full(d.shape, np.nan); full[m] = np.abs(d[m] / ratio - lid[m]) / lid[m]
        depth_png(d / ratio, OUT / f"{k}.png", valid | np.isfinite(d))
        err_png(full, OUT / f"{k}_err.png", m)
        print(k, {kk: v for kk, v in e.items() if kk != "by_range_shape"}, flush=True)
    (OUT / "report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
