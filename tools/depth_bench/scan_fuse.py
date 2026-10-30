"""Fuse the iPhone LiDAR keyframes into one coloured point cloud: z up, metres, floor at z = 0.

Unprojection as in the scan README: x = (u+0.5-cx*s)/(fx*s)*z, y = (v+0.5-cy*s)/(fy*s)*z, ARKit camera point (x,-y,-z),
world = M @ [x,-y,-z,1] with s = 256/1920. ARKit world is y-up; we map (x, y, z) -> (x, -z, y) to get z-up.
Only high-confidence depth (255), every keyframe, pixel stride 2, 2 cm voxels.

usage: scan_fuse.py <scan dir> <out.ply> [--stride 2] [--max-depth 5]
"""
import argparse, json
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scan"); ap.add_argument("out")
    ap.add_argument("--stride", type=int, default=2); ap.add_argument("--max-depth", type=float, default=5.0)
    ap.add_argument("--voxel", type=float, default=0.02)
    a = ap.parse_args()
    K = Path(a.scan) / "keyframes"
    stems = sorted(p.stem for p in (K / "cameras").glob("*.json"))
    to_zup = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
    pts, cols, cams = [], [], []
    for i, st in enumerate(stems):
        c = json.loads((K / "cameras" / f"{st}.json").read_text())
        M = np.array([[c[f"t_{r}{k}"] for k in range(4)] for r in range(3)])
        D = np.asarray(Image.open(K / "depth" / f"{st}.png"), np.float64) / 1000.0
        C = np.asarray(Image.open(K / "confidence" / f"{st}.png"))
        H, W = D.shape
        s = W / c["width"]
        v, u = np.mgrid[0:H:a.stride, 0:W:a.stride]
        z = D[::a.stride, ::a.stride]
        ok = (C[::a.stride, ::a.stride] == 255) & (z > 0.1) & (z < a.max_depth)
        x = (u + 0.5 - c["cx"] * s) / (c["fx"] * s) * z
        y = (v + 0.5 - c["cy"] * s) / (c["fy"] * s) * z
        P = np.stack([x[ok], -y[ok], -z[ok]], 1) @ M[:, :3].T + M[:, 3]
        img = Image.open(K / "images" / f"{st}.jpg")
        sx, sy = img.width / W, img.height / H
        rgb = np.asarray(img.resize((W, H), Image.BILINEAR))
        pts.append(P @ to_zup.T); cols.append(rgb[v[ok], u[ok]] / 255.0)
        cams.append((to_zup @ M[:, 3]).tolist())
        if i % 200 == 0:
            print(i, len(stems), flush=True)
    P, Cc = np.concatenate(pts), np.concatenate(cols)
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P)); pc.colors = o3d.utility.Vector3dVector(Cc)
    pc = pc.voxel_down_sample(a.voxel)
    P = np.asarray(pc.points)
    # floor = lowest big horizontal plane
    lo = np.percentile(P[:, 2], 3)
    band = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P[np.abs(P[:, 2] - lo) < 0.15]))
    (pa, pb, pcn, pd), inl = band.segment_plane(0.02, 3, 1000)
    n = np.array([pa, pb, pcn]); n = n if n[2] > 0 else -n
    floor_z = -pd / pcn if n[2] > 0 else pd / pcn
    floor_z = float(np.median(np.asarray(band.points)[inl][:, 2]))
    pc.translate([0, 0, -floor_z])
    o3d.io.write_point_cloud(a.out, pc)
    meta = {"keyframes": len(stems), "points": len(pc.points), "floor_tilt_deg": round(float(np.degrees(np.arccos(abs(n[2])))), 2),
            "floor_z_arkit_up": round(floor_z, 3), "camera_path_zup": cams[:: max(1, len(cams) // 300)]}
    Path(a.out).with_suffix(".json").write_text(json.dumps(meta))
    print({k: v for k, v in meta.items() if k != "camera_path_zup"})


if __name__ == "__main__":
    main()
