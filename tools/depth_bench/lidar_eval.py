"""Check the robot's camera depth against an iPhone LiDAR scan.

1. load the scan (.ply .obj .glb .gltf .usdz .las .laz .e57 .pts .xyz), metres; make it z-up with the floor at z = 0
2. robot frame -> depth (any model) -> points in a floor frame (z up, floor 0, camera above the origin, looking along +x)
3. find the camera in the scan: grid search over x, y, heading (floors already agree), optionally near a hint, then ICP
4. render the scan's depth from that camera and compare per pixel: AbsRel, delta<1.25, error by distance

usage:
  lidar_eval.py load <scan>                                  # summary + top-down PNG to find the robot's spot
  lidar_eval.py eval <scan> <frame.jpg> <depth.npy> [--hint x,y,yaw_deg] [--radius 1.5] [--name label]
"""
import argparse, json, math, sys
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from r1ai.recon.geometry import Rectifier, r1_fisheye, backproject, body_from_camera, floor_depth  # noqa: E402

OUT = Path(__file__).parent / "lidar"
OUT.mkdir(exist_ok=True)


# ---------------------------------------------------------------- loading
def load_scan(path):
    p = Path(path)
    ext = p.suffix.lower()
    if ext in (".las", ".laz"):
        import laspy
        f = laspy.read(p)
        pts = np.stack([f.x, f.y, f.z], 1)
        cols = np.stack([f.red, f.green, f.blue], 1) / 65535.0 if hasattr(f, "red") else None
        up = "z"
    elif ext == ".e57":
        import pye57
        e = pye57.E57(str(p))
        d = e.read_scan(0, colors=True, ignore_missing_fields=True)
        pts = np.stack([d["cartesianX"], d["cartesianY"], d["cartesianZ"]], 1)
        cols = np.stack([d["colorRed"], d["colorGreen"], d["colorBlue"]], 1) / 255.0 if "colorRed" in d else None
        up = "z"
    elif ext in (".xyz", ".pts", ".txt"):
        a = np.loadtxt(p, skiprows=1 if ext == ".pts" else 0)
        pts, cols, up = a[:, :3], (a[:, -3:] / 255.0 if a.shape[1] >= 6 else None), "auto"
    elif ext in (".obj", ".glb", ".gltf", ".usdz", ".usd", ".stl"):
        import trimesh
        m = trimesh.load(p, force="mesh")
        pc, idx = trimesh.sample.sample_surface(m, 2_000_000)
        pts, cols, up = np.asarray(pc), None, "y"  # glTF/USD and most phone exports are y-up
        try:
            cols = m.visual.to_color().face_colors[idx, :3] / 255.0
        except Exception:
            pass
    else:  # .ply: point cloud or mesh
        pc = o3d.io.read_point_cloud(str(p))
        if len(pc.points) == 0:
            mesh = o3d.io.read_triangle_mesh(str(p))
            pc = mesh.sample_points_uniformly(2_000_000)
        pts = np.asarray(pc.points)
        cols = np.asarray(pc.colors) if pc.has_colors() else None
        up = "auto"
    return pts.astype(np.float64), cols, up


def make_z_up(pts, up):
    """Rotate so the floor normal is +z and translate so the floor is z = 0. 'auto' picks the axis whose lowest
    big plane is horizontal (works for gravity-aligned phone scans in either y-up or z-up)."""
    cands = {"z": np.eye(3), "y": np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)}
    if up != "auto":
        cands = {up: cands[up]}
    best = None
    for name, R in cands.items():
        q = pts @ R.T
        z = q[:, 2]
        lo = np.percentile(z, 2)
        floor = q[np.abs(z - lo) < 0.05]
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(floor[:: max(1, len(floor) // 200000)]))
        if len(pc.points) < 500:
            continue
        (a, b, c, d), inl = pc.segment_plane(0.02, 3, 500)
        n = np.array([a, b, c]); n = n if n[2] > 0 else -n
        score = abs(n[2]) * len(inl)
        if best is None or score > best[0]:
            best = (score, name, R, n)
    _, name, R, n = best
    q = pts @ R.T
    # tilt the measured floor normal onto +z
    v = np.cross(n, [0, 0, 1.0]); s = np.linalg.norm(v)
    if s > 1e-9:
        k = v / s; ang = math.asin(min(1.0, s))
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        Rt = np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K
        q = q @ Rt.T
    q[:, 2] -= np.percentile(q[np.abs(q[:, 2] - np.percentile(q[:, 2], 2)) < 0.05, 2], 50)
    return q, name


def topdown_png(pts, cols, path, res=0.02):
    lo = pts[:, :2].min(0); hi = pts[:, :2].max(0)
    W, H = (np.ceil((hi - lo) / res).astype(int) + 1)
    ij = ((pts[:, :2] - lo) / res).astype(int)
    img = np.full((H, W, 3), 245, np.uint8)
    order = np.argsort(pts[:, 2])  # higher points drawn last
    c = (cols[order] * 255).astype(np.uint8) if cols is not None else np.repeat(
        (np.clip(pts[order, 2] / 2.5, 0, 1) * 200 + 30).astype(np.uint8)[:, None], 3, 1)
    img[H - 1 - ij[order, 1], ij[order, 0]] = c
    # 1 m grid with labels in the file name: origin at lo
    for gx in np.arange(math.ceil(lo[0]), hi[0], 1.0):
        img[:, int((gx - lo[0]) / res)] = (255, 80, 80)
    for gy in np.arange(math.ceil(lo[1]), hi[1], 1.0):
        img[H - 1 - int((gy - lo[1]) / res), :] = (80, 80, 255)
    Image.fromarray(img).save(path)
    return lo, hi


# ---------------------------------------------------------------- robot side
def robot_points(frame_jpg, depth_npy):
    """Robot frame + depth (518x336 rectified z-depth) -> points in a floor frame: camera above the origin,
    optical axis heading +x, z up, floor at 0 (fitted from this frame's own floor, so hanging height doesn't matter)."""
    rgb = np.asarray(Image.open(frame_jpg).convert("RGB"))
    rect = Rectifier(r1_fisheye(rgb.shape[1], rgb.shape[0]), 518, 336)
    r, ok = rect(rgb)
    pin = rect.pinhole
    d = np.load(depth_npy).astype(np.float64)
    ok = ok & np.isfinite(d) & (d > 0.2) & (d < 8)
    Pc = backproject(np.where(ok, d, 0), pin)[ok]
    B = body_from_camera(pin.pitch_deg)
    Pb = Pc @ B.T  # body axes: x forward, y left, z up, camera at origin
    # refine tilt and height from the floor seen in this frame
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(Pb[Pb[:, 2] < np.percentile(Pb[:, 2], 30)]))
    (a, b, c, e), _ = pc.segment_plane(0.03, 3, 500)
    n = np.array([a, b, c]); n = n if n[2] > 0 else -n
    v = np.cross(n, [0, 0, 1.0]); s = np.linalg.norm(v)
    R = np.eye(3)
    if s > 1e-9:
        k = v / s; ang = math.asin(min(1.0, s))
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        R = np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K
    Pf = Pb @ R.T
    h = -np.median(Pf[np.abs(Pf[:, 2] - np.percentile(Pf[:, 2], 5)) < 0.05, 2])
    Pf[:, 2] += h
    cam = {"R_cam_to_floor": (R @ B).tolist(), "height_m": float(h), "pin": [pin.width, pin.height, pin.f]}
    return Pf, r[ok] / 255.0, cam, ok, d


# ---------------------------------------------------------------- alignment
def place(P, x, y, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return P @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T + [x, y, 0]


def search_pose(scan, robot, hint=None, radius=1.5, step=0.10, yaw_step_deg=5, yaw_window=60):
    """Coarse 3-DoF search (x, y, heading; floors already agree): share of the robot's points above the floor that
    fall in an occupied 5 cm voxel of the scan (dilated by one voxel). Vectorised over points per pose."""
    V = 0.05
    lo = scan.min(0) - 0.5
    idx = np.floor((scan - lo) / V).astype(int)
    shape = idx.max(0) + 3
    occ = np.zeros(shape, bool)
    occ[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    from scipy.ndimage import binary_dilation
    occ = binary_dilation(occ, iterations=1)
    R = robot[robot[:, 2] > 0.08]
    R = R[np.random.default_rng(0).choice(len(R), min(4000, len(R)), replace=False)]
    if hint is not None:
        xs = np.arange(hint[0] - radius, hint[0] + radius + 1e-9, step)
        ys = np.arange(hint[1] - radius, hint[1] + radius + 1e-9, step)
        yaws = np.radians(np.arange(hint[2] - yaw_window, hint[2] + yaw_window + 1e-9, yaw_step_deg))
    else:
        l2, h2 = scan[:, :2].min(0), scan[:, :2].max(0)
        xs, ys = np.arange(l2[0], h2[0], step * 2), np.arange(l2[1], h2[1], step * 2)
        yaws = np.radians(np.arange(0, 360, yaw_step_deg))
    best = (-1.0, None)
    for yaw in yaws:
        Q0 = place(R, 0, 0, yaw)
        for x in xs:
            Q1 = Q0 + [x, 0, 0]
            for y in ys:
                k = np.floor((Q1 + [0, y, 0] - lo) / V).astype(int)
                inb = np.all((k >= 0) & (k < shape), 1)
                share = occ[k[inb, 0], k[inb, 1], k[inb, 2]].sum() / len(R)
                if share > best[0]:
                    best = (share, (x, y, yaw))
    return best[1], best[0]


def icp(scan, robot, init):
    S = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(scan)).voxel_down_sample(0.02)
    S.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30))
    Rb = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(robot)).voxel_down_sample(0.02)
    x, y, yaw = init
    T0 = np.eye(4); c, s = math.cos(yaw), math.sin(yaw); T0[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]; T0[:3, 3] = [x, y, 0]
    r = None
    for dist in (0.3, 0.1, 0.04):
        r = o3d.pipelines.registration.registration_icp(Rb, S, dist, T0 if r is None else r.transformation,
                                                         o3d.pipelines.registration.TransformationEstimationPointToPlane())
    return r.transformation, r.fitness, r.inlier_rmse


# ---------------------------------------------------------------- evaluation
def render_depth(scan, T_floor_from_cam_world, pin_wh_f, splat=2):
    """Z-buffer the scan into the robot camera (518x336 pinhole): per-pixel nearest z-depth."""
    W, H, f = pin_wh_f
    Tinv = np.linalg.inv(T_floor_from_cam_world)
    Pc = scan @ Tinv[:3, :3].T + Tinv[:3, 3]
    m = Pc[:, 2] > 0.1
    Pc = Pc[m]
    u = (f * Pc[:, 0] / Pc[:, 2] + W / 2).astype(int); v = (f * Pc[:, 1] / Pc[:, 2] + H / 2).astype(int)
    D = np.full((H, W), np.inf)
    for du in range(-splat + 1, splat):
        for dv in range(-splat + 1, splat):
            uu, vv = u + du, v + dv
            ok = (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
            np.minimum.at(D, (vv[ok], uu[ok]), Pc[ok, 2])
    D[~np.isfinite(D)] = np.nan
    return D


def compare(pred, ref, ok):
    m = ok & np.isfinite(pred) & np.isfinite(ref) & (ref > 0.2) & (ref < 8)
    p, r = pred[m], ref[m]
    e = {"pixels": int(m.sum()), "absrel": float(np.mean(np.abs(p - r) / r)),
         "delta1": float(np.mean(np.maximum(p / r, r / p) < 1.25)), "median_ratio": float(np.median(p / r))}
    s = np.median(r / p); q = p * s
    e["absrel_scaled"] = float(np.mean(np.abs(q - r) / r))
    bins = [(0.2, 1), (1, 2), (2, 3), (3, 5), (5, 8)]
    e["by_range"] = {f"{a}-{b} m": round(float(np.mean(np.abs(p[(r >= a) & (r < b)] - r[(r >= a) & (r < b)]) / r[(r >= a) & (r < b)])), 3)
                     for a, b in bins if ((r >= a) & (r < b)).sum() > 100}
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in e.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["load", "eval"])
    ap.add_argument("scan")
    ap.add_argument("frame", nargs="?")
    ap.add_argument("depths", nargs="*", help="one or more depth .npy (518x336) for the same frame")
    ap.add_argument("--hint", help="x,y,yaw_deg of the camera in the scan's top-down frame")
    ap.add_argument("--radius", type=float, default=1.5)
    a = ap.parse_args()
    pts, cols, up = load_scan(a.scan)
    pts, used = make_z_up(pts, up)
    stem = Path(a.scan).stem
    if a.cmd == "load":
        lo, hi = topdown_png(pts, cols, OUT / f"{stem}_topdown.png")
        print(json.dumps({"points": len(pts), "up_axis": used, "x_range": [round(lo[0], 2), round(hi[0], 2)],
                          "y_range": [round(lo[1], 2), round(hi[1], 2)], "height_max": round(float(np.percentile(pts[:, 2], 99.5)), 2),
                          "topdown": str(OUT / f'{stem}_topdown.png')}))
        np.save(OUT / f"{stem}_zup.npy", pts.astype(np.float32))
        return
    scan = pts[np.random.default_rng(0).choice(len(pts), min(len(pts), 1_500_000), replace=False)]
    report = {}
    first = a.depths[0]
    Pf, C, cam, ok, _ = robot_points(a.frame, first)
    hint = tuple(map(float, a.hint.split(","))) if a.hint else None
    if hint:
        hint = (hint[0], hint[1], hint[2])
    init, share = search_pose(scan, Pf, hint, a.radius)
    T, fit, rmse = icp(scan, Pf, init)
    yaw_icp = math.degrees(math.atan2(T[1, 0], T[0, 0]))
    report["pose"] = {"search": [round(init[0], 2), round(init[1], 2), round(math.degrees(init[2]), 1)], "search_share": round(share, 3),
                      "icp": [round(T[0, 3], 3), round(T[1, 3], 3), round(yaw_icp, 2), round(T[2, 3], 3)],
                      "icp_fitness": round(fit, 3), "icp_rmse_m": round(rmse, 3), "camera_height_m": round(cam["height_m"], 3)}
    # camera -> world: floor frame camera at (0,0,h) with R_cam_to_floor, then T
    Tcam = np.eye(4); Tcam[:3, :3] = np.array(cam["R_cam_to_floor"]); Tcam[:3, 3] = [0, 0, cam["height_m"]]
    Tw = T @ Tcam
    ref = render_depth(scan, Tw, cam["pin"])
    np.save(OUT / "lidar_depth.npy", ref.astype(np.float32))
    for dp in a.depths:
        pred = np.load(dp).astype(np.float64)
        report[Path(dp).stem] = compare(pred, ref, ok | np.isfinite(pred))
    print(json.dumps(report, indent=1))
    (OUT / "report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
