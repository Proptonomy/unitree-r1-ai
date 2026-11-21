"""Convert an AVPCapture 3D room scan or demonstration take (`scene.ply` + `scene.json`)
into a metric MuJoCo / Robot World package (`world.json`, `scene.xml`, `init.ply`, `T_world_from_capture.json`).

    uv run python avp/splats/avp_scene_to_world.py <take_or_scan_dir> <out_world_dir> [--world-id bedroom_scan]

Works today with ARKit's public `SceneReconstructionProvider` mesh (no Apple Enterprise camera licence needed),
and automatically emits `transforms_nerfstudio.json` when calibrated camera JSONL (`cam_left.frames.jsonl`) is present.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

SH0 = 0.28209479177387814

SEMANTIC_NAMES: dict[int, str] = {
    0: "none",
    1: "wall",
    2: "floor",
    3: "ceiling",
    4: "table",
    5: "seat",
    6: "window",
    7: "door",
    8: "stairs",
    9: "bed",
    10: "cabinet",
    11: "appliance",
    12: "tv",
    13: "plant",
}

SEMANTIC_RGBA: dict[str, tuple[float, float, float, float]] = {
    "wall": (0.88, 0.87, 0.84, 1.0),
    "floor": (0.73, 0.61, 0.47, 1.0),
    "table": (0.57, 0.66, 0.75, 1.0),
    "seat": (0.65, 0.52, 0.42, 1.0),
    "door": (0.44, 0.66, 0.60, 1.0),
    "stairs": (0.86, 0.65, 0.37, 1.0),
    "bed": (0.47, 0.60, 0.84, 1.0),
    "cabinet": (0.62, 0.56, 0.49, 1.0),
    "appliance": (0.64, 0.68, 0.71, 1.0),
}

OBSTACLE_CLASSES = ("bed", "table", "seat", "cabinet", "appliance", "stairs", "wall")


def read_avp_scene_ply(path: Path) -> dict[str, np.ndarray]:
    """Read binary_little_endian PLY written by SceneStore.write(to:) in AVPCapture."""
    raw = Path(path).read_bytes()
    marker = b"end_header\n"
    idx = raw.find(marker)
    if idx < 0:
        raise ValueError(f"{path}: missing PLY end_header")
    header_lines = raw[:idx].decode("ascii", "replace").splitlines()
    body = memoryview(raw)[idx + len(marker):]

    n_verts = 0
    n_faces = 0
    for ln in header_lines:
        parts = ln.strip().split()
        if len(parts) == 3 and parts[0] == "element":
            if parts[1] == "vertex":
                n_verts = int(parts[2])
            elif parts[1] == "face":
                n_faces = int(parts[2])

    vert_dtype = np.dtype([
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
        ("semantic_id", "u1"),
    ])
    vert_bytes = n_verts * vert_dtype.itemsize
    if len(body) < vert_bytes:
        raise ValueError(f"{path}: truncated vertex buffer ({len(body)} < {vert_bytes})")
    v = np.frombuffer(body[:vert_bytes], dtype=vert_dtype, count=n_verts)

    face_dtype = np.dtype([
        ("count", "u1"),
        ("i0", "<i4"), ("i1", "<i4"), ("i2", "<i4"),
        ("semantic_id", "u1"),
    ])
    face_bytes = n_faces * face_dtype.itemsize
    if len(body) < vert_bytes + face_bytes:
        raise ValueError(f"{path}: truncated face buffer")
    f = np.frombuffer(body[vert_bytes:vert_bytes + face_bytes], dtype=face_dtype, count=n_faces)
    if n_faces and not np.all(f["count"] == 3):
        raise ValueError(f"{path}: expected triangle faces (count=3)")

    positions = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float64)
    normals = np.stack([v["nx"], v["ny"], v["nz"]], axis=1).astype(np.float64)
    colors = np.stack([v["red"], v["green"], v["blue"]], axis=1).astype(np.float32) / 255.0
    faces = np.stack([f["i0"], f["i1"], f["i2"]], axis=1).astype(np.int32) if n_faces else np.zeros((0, 3), np.int32)
    face_sem = f["semantic_id"].astype(np.uint8) if n_faces else np.zeros((0,), np.uint8)
    return {
        "positions": positions,
        "normals": normals,
        "colors": colors,
        "vert_semantic": v["semantic_id"].astype(np.uint8),
        "faces": faces,
        "face_semantic": face_sem,
    }


def transform_points(T: np.ndarray, P: np.ndarray) -> np.ndarray:
    return (P @ T[:3, :3].T) + T[:3, 3]


def voxel_thin(P: np.ndarray, C: np.ndarray, voxel: float = 0.03) -> tuple[np.ndarray, np.ndarray]:
    if len(P) == 0:
        return P.astype(np.float32), C.astype(np.float32)
    key = np.floor(P / voxel).astype(np.int64)
    key -= key.min(axis=0)
    span = key.max(axis=0) + 1
    flat = key[:, 0] * (span[1] * span[2]) + key[:, 1] * span[2] + key[:, 2]
    _, inv, counts = np.unique(flat, return_inverse=True, return_counts=True)
    out_p = np.stack([np.bincount(inv, P[:, i]) / counts for i in range(3)], axis=1).astype(np.float32)
    out_c = np.stack([np.bincount(inv, C[:, i]) / counts for i in range(3)], axis=1).astype(np.float32)
    return out_p, out_c


def write_init_gaussians(path: Path, P: np.ndarray, C: np.ndarray, voxel: float = 0.03, opacity: float = 0.35) -> int:
    P_thin, C_thin = voxel_thin(P, C, voxel=voxel)
    n = len(P_thin)
    names = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    arr = np.zeros(n, dtype=[(nm, "<f4") for nm in names])
    if n:
        arr["x"], arr["y"], arr["z"] = P_thin.T
        arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"] = ((C_thin - 0.5) / SH0).T
        arr["opacity"] = float(np.log(opacity / (1.0 - opacity)))
        log_s = float(np.log(max(voxel * 0.75, 0.005)))
        arr["scale_0"] = arr["scale_1"] = arr["scale_2"] = log_s
        arr["rot_0"] = 1.0
    head = f"ply\nformat binary_little_endian 1.0\nelement vertex {n}\n" + "".join(f"property float {nm}\n" for nm in names) + "end_header\n"
    with path.open("wb") as fh:
        fh.write(head.encode("ascii"))
        arr.tofile(fh)
    return n


def _cluster_triangles_2d(tri_lo: np.ndarray, tri_hi: np.ndarray, pad_m: float = 0.08) -> list[np.ndarray]:
    """Group triangles whose XY bounding boxes touch within `pad_m` into connected physical objects, independent of triangle size."""
    n = len(tri_lo)
    if n == 0:
        return []
    lo2 = tri_lo[:, :2] - pad_m
    hi2 = tri_hi[:, :2] + pad_m
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # Spatial hash at coarse 0.5 m buckets so even 50k ARKit triangles cluster in milliseconds.
    bucket_m = 0.5
    b_lo = np.floor(lo2 / bucket_m).astype(np.int32)
    b_hi = np.floor(hi2 / bucket_m).astype(np.int32)
    buckets: dict[tuple[int, int], list[int]] = {}
    for i in range(n):
        for bx in range(int(b_lo[i, 0]), int(b_hi[i, 0]) + 1):
            for by in range(int(b_lo[i, 1]), int(b_hi[i, 1]) + 1):
                cell = buckets.setdefault((bx, by), [])
                for j in cell:
                    if find(i) != find(j):
                        if lo2[i, 0] <= hi2[j, 0] and hi2[i, 0] >= lo2[j, 0] and lo2[i, 1] <= hi2[j, 1] and hi2[i, 1] >= lo2[j, 1]:
                            union(i, j)
                cell.append(i)

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    out = [np.asarray(idxs, dtype=np.int32) for idxs in groups.values()]
    out.sort(key=lambda a: -len(a))
    return out


def extract_semantic_boxes(pos_mj: np.ndarray, faces: np.ndarray, face_sem: np.ndarray) -> list[dict[str, Any]]:
    """Build clean axis-aligned MuJoCo collision boxes per connected semantic object."""
    boxes: list[dict[str, Any]] = []
    if len(faces) == 0:
        return boxes
    tri_lo_all = pos_mj[faces].min(axis=1)
    tri_hi_all = pos_mj[faces].max(axis=1)

    for sem_id, sem_name in SEMANTIC_NAMES.items():
        if sem_name not in OBSTACLE_CLASSES:
            continue
        mask = (face_sem == sem_id) & (tri_hi_all[:, 2] > 0.05)
        if not np.any(mask):
            continue
        t_lo = tri_lo_all[mask]
        t_hi = tri_hi_all[mask]
        pad = 0.05 if sem_name == "wall" else 0.08
        clusters = _cluster_triangles_2d(t_lo, t_hi, pad_m=pad)
        for ci, tri_idx in enumerate(clusters[:16]):
            lo = t_lo[tri_idx].min(axis=0).copy()
            hi = t_hi[tri_idx].max(axis=0).copy()
            if sem_name in ("bed", "table", "seat", "cabinet", "appliance"):
                lo[2] = 0.0
            half = np.maximum((hi - lo) * 0.5, np.array([0.04, 0.04, 0.04]))
            if half[2] < 0.08:
                continue
            center = np.array([(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, lo[2] + half[2]])
            boxes.append({
                "name": f"{sem_name}_{ci}",
                "kind": sem_name,
                "center": [round(float(v), 4) for v in center],
                "half": [round(float(v), 4) for v in half],
                "rgba": list(SEMANTIC_RGBA[sem_name]),
            })
    return boxes


def choose_spawn(floor_lo: np.ndarray, floor_hi: np.ndarray, boxes: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Pick a collision-free robot spawn facing the primary bed or table if present."""
    anchors: dict[str, Any] = {}
    focus = next((b for b in boxes if b["kind"] == "bed"), None) or next((b for b in boxes if b["kind"] == "table"), None)

    def clear_at(xy: np.ndarray, margin: float = 0.32) -> bool:
        for b in boxes:
            c = np.asarray(b["center"][:2])
            h = np.asarray(b["half"][:2]) + margin
            if abs(xy[0] - c[0]) < h[0] and abs(xy[1] - c[1]) < h[1]:
                return False
        return True

    if focus is not None:
        fc = np.asarray(focus["center"][:2], dtype=float)
        fh = np.asarray(focus["half"][:2], dtype=float)
        stand_dist = 0.42
        candidates = [
            (np.array([fc[0], fc[1] - fh[1] - stand_dist]), math.pi / 2),
            (np.array([fc[0], fc[1] + fh[1] + stand_dist]), -math.pi / 2),
            (np.array([fc[0] - fh[0] - stand_dist, fc[1]]), 0.0),
            (np.array([fc[0] + fh[0] + stand_dist, fc[1]]), math.pi),
        ]
        chosen_xy, chosen_yaw = candidates[0]
        for cand_xy, cand_yaw in candidates:
            if clear_at(cand_xy, margin=0.26):
                chosen_xy, chosen_yaw = cand_xy, cand_yaw
                break
        spawn = {
            "id": "main",
            "label": "Workspace",
            "x": round(float(chosen_xy[0]), 3),
            "y": round(float(chosen_xy[1]), 3),
            "yaw": round(float(chosen_yaw), 4),
            "arms_down": True,
        }
        anchors["main"] = {
            "kind": "bedroom" if focus["kind"] == "bed" else "kitchen",
            "stand": [spawn["x"], spawn["y"]],
            "facing_yaw": spawn["yaw"],
            focus["kind"]: {"center": focus["center"], "half": focus["half"]},
        }
        return spawn, anchors

    mid = 0.5 * (floor_lo[:2] + floor_hi[:2])
    return {"id": "main", "label": "Room", "x": round(float(mid[0]), 3), "y": round(float(mid[1]), 3), "yaw": 0.0, "arms_down": True}, anchors


def render_scene_xml(world_id: str, boxes: list[dict[str, Any]], ceiling_z: float) -> str:
    lines = [
        f'<mujoco model="{world_id}">',
        '  <compiler angle="radian" coordinate="local"/>',
        '  <option timestep="0.002" gravity="0 0 -9.81"/>',
        '  <visual>',
        '    <headlight ambient="0.45 0.45 0.48" diffuse="0.55 0.55 0.52" specular="0.1 0.1 0.1"/>',
        '  </visual>',
        '  <worldbody>',
        f'    <light name="room_key" pos="0 0 {max(2.2, round(ceiling_z - 0.15, 2))}" dir="0 0 -1" diffuse="0.85 0.84 0.80"/>',
        '    <geom name="floor" type="plane" size="8 8 0.05" rgba="0.73 0.61 0.47 1" friction="0.9 0.005 0.0001"/>',
    ]
    for b in boxes:
        cx, cy, cz = b["center"]
        hx, hy, hz = b["half"]
        r, g, bl, a = b["rgba"]
        lines.append(
            f'    <geom name="{b["name"]}" type="box" pos="{cx:.4f} {cy:.4f} {cz:.4f}" '
            f'size="{hx:.4f} {hy:.4f} {hz:.4f}" rgba="{r:.2f} {g:.2f} {bl:.2f} {a:.2f}" '
            f'contype="1" conaffinity="1" friction="0.8 0.005 0.0001"/>'
        )
    lines += [
        "  </worldbody>",
        "</mujoco>",
        "",
    ]
    return "\n".join(lines)


def align_tracks_summary(take_dir: Path, T_mj_from_ar: np.ndarray) -> dict[str, Any] | None:
    tracks_file = take_dir / "tracks.avp"
    if not tracks_file.exists():
        tracks_file = take_dir / "avp.tracks.avp"
    if not tracks_file.exists():
        return None
    import sys
    mac_dir = Path(__file__).resolve().parents[1] / "mac"
    if str(mac_dir) not in sys.path:
        sys.path.insert(0, str(mac_dir))
    import wire  # type: ignore

    tr = wire.load(tracks_file)
    summary: dict[str, Any] = {"tracks_file": tracks_file.name, "source": tr.source, "duration_s": round(tr.duration(), 3), "hands": {}}
    for side in ("left", "right"):
        poses = tr.pose.get(side)
        tracked = tr.tracked.get(side)
        if poses is None or len(poses) == 0:
            continue
        valid = poses[tracked] if tracked is not None and np.any(tracked) else poses
        wrists_ar = valid[:, 0, :3]
        wrists_mj = transform_points(T_mj_from_ar, wrists_ar)
        summary["hands"][side] = {
            "samples": int(len(poses)),
            "tracked_samples": int(np.sum(tracked)) if tracked is not None else int(len(poses)),
            "wrist_bounds_mujoco": {
                "min": [round(float(v), 4) for v in wrists_mj.min(axis=0)],
                "max": [round(float(v), 4) for v in wrists_mj.max(axis=0)],
            },
        }
    return summary


def export_nerfstudio_if_present(take_dir: Path, out_dir: Path, T_mj_from_ar: np.ndarray) -> int:
    """If calibrated ARKit camera frame JSONLs exist (cam_left/right.frames.jsonl), emit transforms_nerfstudio.json."""
    frames_out: list[dict[str, Any]] = []
    for cam in ("cam_left", "cam_right"):
        jsonl = take_dir / f"{cam}.frames.jsonl"
        mov = take_dir / f"{cam}.mov"
        if not jsonl.exists() or not mov.exists():
            continue
        for line in jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            ext = row.get("extrinsics")
            if not isinstance(ext, list) or len(ext) != 16:
                continue
            # AVPCapture stores column-major 4x4 ARKit extrinsics.
            c2w_ar = np.asarray(ext, dtype=np.float64).reshape(4, 4, order="F")
            c2w_mj = T_mj_from_ar @ c2w_ar
            frames_out.append({
                "camera": cam,
                "video_file": mov.name,
                "frame_index": int(row["i"]),
                "t_device_s": float(row["t"]),
                "w": int(row["width"]),
                "h": int(row["height"]),
                "fl_x": float(row["fx"]),
                "fl_y": float(row["fy"]),
                "cx": float(row["cx"]),
                "cy": float(row["cy"]),
                "transform_matrix": c2w_mj.tolist(),
            })
    if frames_out:
        payload = {"camera_model": "PINHOLE", "ply_file_path": "init.ply", "frames": frames_out}
        (out_dir / "transforms_nerfstudio.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return len(frames_out)


def convert_avp_scene(take_dir: Path, out_dir: Path, world_id: str | None = None, name: str | None = None,
                      voxel: float = 0.03) -> dict[str, Any]:
    take_dir = Path(take_dir)
    out_dir = Path(out_dir)
    ply_path = take_dir / "scene.ply"
    meta_path = take_dir / "scene.json"
    if not ply_path.exists() or not meta_path.exists():
        raise FileNotFoundError(f"Expected scene.ply and scene.json in {take_dir}")

    scene_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    mesh = read_avp_scene_ply(ply_path)
    T = np.asarray(scene_meta["T_mujoco_from_arkit"], dtype=np.float64)
    if T.shape != (4, 4):
        raise ValueError("scene.json T_mujoco_from_arkit must be 4x4")

    pos_mj = transform_points(T, mesh["positions"])
    lo = pos_mj.min(axis=0) if len(pos_mj) else np.zeros(3)
    hi = pos_mj.max(axis=0) if len(pos_mj) else np.array([2.0, 2.0, 2.4])
    ceiling_z = float(max(2.2, min(3.5, hi[2])))

    boxes = extract_semantic_boxes(pos_mj, mesh["faces"], mesh["face_semantic"])
    spawn, anchors = choose_spawn(lo, hi, boxes)

    wid = world_id or f"avp_{take_dir.name.lower().replace('-', '_')}"
    is_synthetic = scene_meta.get("source") == "synthetic"
    room_kind = "bedroom" if any(b["kind"] == "bed" for b in boxes) else ("kitchen" if any(b["kind"] == "table" for b in boxes) else "other")
    poly = [
        [round(float(lo[0]), 3), round(float(lo[1]), 3)],
        [round(float(hi[0]), 3), round(float(lo[1]), 3)],
        [round(float(hi[0]), 3), round(float(hi[1]), 3)],
        [round(float(lo[0]), 3), round(float(hi[1]), 3)],
    ]

    out_dir.mkdir(parents=True, exist_ok=True)
    n_gaussians = write_init_gaussians(out_dir / "init.ply", pos_mj, mesh["colors"], voxel=voxel)
    xml_text = render_scene_xml(wid, boxes, ceiling_z=ceiling_z)
    (out_dir / "scene.xml").write_text(xml_text, encoding="utf-8")

    ply_sha256 = hashlib.sha256(ply_path.read_bytes()).hexdigest()
    tracks_alignment = align_tracks_summary(take_dir, T)
    n_cam_frames = export_nerfstudio_if_present(take_dir, out_dir, T)

    world_json: dict[str, Any] = {
        "format": 1,
        "id": wid,
        "name": name or f"Vision Pro Scan ({take_dir.name})",
        "kind": "synthetic" if is_synthetic else "scan",
        "floors": [{"z": 0.0, "height": round(ceiling_z, 2)}],
        "rooms": [{"id": "main", "label": room_kind.capitalize(), "kind": room_kind, "polygon": poly, "floor": 0}],
        "spawns": [spawn],
        "movables": [],
        "tasks": [],
        "anchors": anchors,
        "notes": [
            f"Converted from AVPCapture {ply_path.name} ({len(mesh['faces'])} triangles, floor source: {scene_meta.get('floor_source', 'unknown')}).",
            "Coordinates share the exact ARKit capture world frame via T_world_from_capture.json.",
        ],
        "checks": {
            "source_ply_sha256": ply_sha256,
            "triangles": int(len(mesh["faces"])),
            "colliders": len(boxes),
            "init_gaussians": n_gaussians,
            "nerfstudio_camera_frames": n_cam_frames,
        },
    }
    (out_dir / "world.json").write_text(json.dumps(world_json, indent=2), encoding="utf-8")

    reg = {
        "schema": "avpcapture.world_registration.v1",
        "world_id": wid,
        "source": scene_meta.get("source", "arkit"),
        "source_ply_sha256": ply_sha256,
        "floor_y_arkit": scene_meta.get("floor_y"),
        "T_world_from_capture": T.tolist(),
        "T_capture_from_world": np.linalg.inv(T).tolist(),
        "colliders": boxes,
        "tracks_alignment": tracks_alignment,
    }
    (out_dir / "T_world_from_capture.json").write_text(json.dumps(reg, indent=2), encoding="utf-8")
    return {"world": world_json, "registration": reg}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("take_dir", type=Path, help="AVPCapture take or room-scan folder containing scene.ply and scene.json")
    ap.add_argument("out_dir", type=Path, help="Output world package directory")
    ap.add_argument("--world-id", default=None)
    ap.add_argument("--name", default=None)
    ap.add_argument("--voxel", type=float, default=0.03)
    args = ap.parse_args(argv)
    res = convert_avp_scene(args.take_dir, args.out_dir, world_id=args.world_id, name=args.name, voxel=args.voxel)
    print(json.dumps(res["world"]["checks"], indent=2))


if __name__ == "__main__":
    main()
