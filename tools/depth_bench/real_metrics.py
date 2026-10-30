"""Region-aware scores against the LiDAR: all pixels, static structure (floor + walls), floor only.

Pose from the NPU depth (as real_eval.py), then one ray cast that also returns where each ray hits. A pixel is
- floor: the hit is within 4 cm of the local floor;
- wall: the hit is within 6 cm of one of the map's wall segments (sim-scene.json) and 0.1-2.5 m up;
everything else (furniture, glass the LiDAR saw through, things moved since the scan) counts only in "all".

usage: real_metrics.py <hint x> <hint y> <look-at x> <look-at y>
"""
import json, math, sys
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image

ARGS = sys.argv[1:]
sys.argv = ["x"]
import lidar_eval as L  # noqa: E402
import real_eval as R  # noqa: E402

ROOT = Path(__file__).parent
OUT = ROOT / "lidar" / "real"


def wall_mask(hits_map, walls, tol=0.06):
    m = np.zeros(len(hits_map), bool)
    xy, z = hits_map[:, :2], hits_map[:, 2]
    for w in walls:
        a, b = np.array(w["from"]), np.array(w["to"])
        ab = b - a
        t = np.clip(((xy - a) @ ab) / max(ab @ ab, 1e-9), 0, 1)
        d = np.linalg.norm(xy - (a + t[:, None] * ab), axis=1)
        m |= (d < tol) & (z > 0.1) & (z < 2.5)
    return m


def score(d, lid, m):
    p, r = d[m], lid[m]
    if len(p) < 200:
        return None
    ratio = float(np.median(p / r))
    q = p / ratio
    return {"pixels": int(m.sum()), "absrel_metric": round(float(np.mean(np.abs(p - r) / r)), 4), "scale_ratio": round(ratio, 3),
            "absrel_shape": round(float(np.mean(np.abs(q - r) / r)), 4),
            "delta1_shape": round(float(np.mean(np.maximum(q / r, r / q) < 1.25)), 4),
            "within_5pct": round(float(np.mean(np.abs(q - r) / r < 0.05)), 3)}


def main():
    hx, hy, lx, ly = map(float, ARGS[:4])
    yaw_hint = math.degrees(math.atan2(ly - hy, lx - hx)) % 360
    P = np.asarray(o3d.io.read_point_cloud(str(ROOT / "scan/robot/points.ply")).points)
    Tl, _ = R.level_frame(P, (hx, hy))
    region = P[np.hypot(P[:, 0] - hx, P[:, 1] - hy) < 7] @ Tl[:3, :3].T + Tl[:3, 3]
    mesh = o3d.io.read_triangle_mesh(str(ROOT / "scan/robot/mesh.ply"))
    V = np.asarray(mesh.vertices) @ Tl[:3, :3].T + Tl[:3, 3]
    mesh.vertices = o3d.utility.Vector3dVector(V)
    mesh.remove_vertices_by_mask(~(np.hypot(V[:, 0] - hx, V[:, 1] - hy) < 9))
    mesh_t = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
    frame = ROOT / "robot/run2/frame.jpg"
    Pf, C, cam, ok, _ = L.robot_points(frame, ROOT / "lidar/real_npu_fp16.npy")
    a = R.align(region, Pf, (hx, hy, yaw_hint), None)
    Tcam = np.eye(4); Tcam[:3, :3] = np.array(cam["R_cam_to_floor"]); Tcam[:3, 3] = [0, 0, cam["height_m"] * a["scale"]]
    Tw = a["T"] @ Tcam
    W, H, f = cam["pin"]
    lid = R.raycast(mesh_t, Tw, W, H, f)
    v, u = np.mgrid[0:H, 0:W]
    dirs = np.stack([(u + 0.5 - W / 2) / f, (v + 0.5 - H / 2) / f, np.ones_like(u, float)], -1) @ Tw[:3, :3].T
    hits = Tw[:3, 3] + dirs * lid[..., None]  # leveled local frame
    Tinv = np.linalg.inv(Tl)
    hits_map = hits.reshape(-1, 3) @ Tinv[:3, :3].T + Tinv[:3, 3]
    walls = json.loads((ROOT / "scan/robot/sim-scene.json").read_text())["walls"]
    rect_ok = np.asarray(Image.open(ROOT / "lidar/real_rect.jpg").convert("L")) > 0
    valid = rect_ok & np.isfinite(lid) & (lid > 0.2) & (lid < 8)
    floor = valid & (np.abs(hits[..., 2]) < 0.04)
    wall = valid & wall_mask(np.nan_to_num(hits_map), walls).reshape(H, W) & ~floor
    regions = {"all": valid, "static (floor + walls)": floor | wall, "floor": floor, "walls": wall}
    # region picture: floor blue, walls green, other grey
    img = np.full((H, W, 3), 60, np.uint8)
    img[valid] = (150, 150, 150); img[wall] = (90, 190, 110); img[floor] = (80, 130, 220)
    Image.fromarray(img).save(OUT / "regions.png")
    out = {"pose": {"x": round(a["x"], 3), "y": round(a["y"], 3), "yaw_deg": round(a["yaw"], 2), "scale": round(a["scale"], 3),
                    "camera_height_m": round(float(Tw[2, 3]), 3), "icp_rmse_m": round(a["rmse"], 3)},
           "region_share": {k: round(float(m.sum() / valid.sum()), 3) for k, m in regions.items()}, "models": {}}
    for k in R.MODELS:
        d = np.load(ROOT / f"lidar/real_{k}.npy").astype(np.float64)
        fin = np.isfinite(d) & (d > 0)
        out["models"][k] = {"label": R.LABELS[k], **{name: score(d, lid, m & fin) for name, m in regions.items()}}
        print(k, {n: (s["absrel_shape"], s["delta1_shape"], s["scale_ratio"]) if s else None for n, s in out["models"][k].items() if n != "label"}, flush=True)
    (OUT / "metrics.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["pose"]), json.dumps(out["region_share"]))


if __name__ == "__main__":
    main()
