"""Viewpoints for splatworld-check and the G1's pose for the overlay.

    sim/household/.venv/bin/python avp/splats/make_views.py SCAN OUT [--assets avp/native/G1Assets] [--robot-x 10.99 --robot-y 9.62 --robot-yaw 76.7]

Writes views.json (eye height, along the scanner's own route, so there is something to see), walk.json (the route as a walk for the bench) and robot_poses.bin (the G1 standing at the
given spot in MuJoCo's world, 7 floats per body as avp/native publishes them, in a form RobotPass reads).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from prep_scan import load_cameras


def cam_pose(c: dict) -> tuple[np.ndarray, float, float]:
    M = c["c2w"]
    forward = -M[:3, 2]  # ARKit camera looks down -z
    return M[:3, 3], float(np.arctan2(forward[1], forward[0])), float(np.arcsin(np.clip(forward[2], -1, 1)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scan", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--assets", type=Path, default=Path("avp/native/G1Assets"))
    ap.add_argument("--robot-x", type=float, default=10.99)
    ap.add_argument("--robot-y", type=float, default=9.62)
    ap.add_argument("--robot-yaw", type=float, default=76.7, help="degrees")
    ap.add_argument("--world", type=Path, help="world.json: also a view from each of its spawns; the robot stands 2 m ahead of the first")
    ap.add_argument("--eye", type=float, default=1.6)
    ap.add_argument("--fov-y", type=float, default=60.0, help="degrees")
    ap.add_argument("--ahead", type=float, default=2.0, help="m: with --world, how far ahead of the first spawn the robot stands")
    ap.add_argument("--cam-dist", type=float, default=2.2, help="m: the robot views' distance from it")
    ap.add_argument("--set", action="store_true", help="SCAN is a Brush set (transforms.json, e.g. prep_eyeful.py's), not a Proptonomy Scan")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.set:   # nerfstudio cameras look down -z too
        cams = [dict(c2w=np.array(f["transform_matrix"])) for f in json.load(open(a.scan / "transforms.json"))["frames"]]
    else:
        cams = load_cameras(a.scan)
    fov = float(np.radians(a.fov_y))

    views = []
    for i, c in enumerate(cams[len(cams) // 16 :: len(cams) // 8][:8]):
        p, yaw, pitch = cam_pose(c)
        views.append(dict(name=f"route_{i}", eye=[float(p[0]), float(p[1]), a.eye], yaw=yaw, pitch=float(np.clip(pitch, -0.3, 0.1)), fov_y=fov))
    # the robot from 2.2 m away, facing it, at eye height
    yaw = np.radians(a.robot_yaw)
    rx, ry = a.robot_x, a.robot_y
    if a.world:
        spawns = json.load(open(a.world))["spawns"]
        for sp in spawns:
            views.append(dict(name=f"spawn_{sp['id']}", eye=[sp["x"], sp["y"], a.eye], yaw=sp["yaw"], pitch=-0.12, fov_y=fov))
        first = spawns[0]
        rx, ry = first["x"] + a.ahead * float(np.cos(first["yaw"])), first["y"] + a.ahead * float(np.sin(first["yaw"]))
        yaw = first["yaw"] + np.pi  # faces the person
    for name, turn in (("robot_front", 0.0), ("robot_side", np.pi / 2), ("robot_back", np.pi)):
        look = yaw + turn
        views.append(dict(name=name, eye=[rx + a.cam_dist * float(np.cos(look)), ry + a.cam_dist * float(np.sin(look)), a.eye], yaw=float(look + np.pi), pitch=-0.25, fov_y=fov))
    json.dump(views, open(a.out / "views.json", "w"), indent=0)

    walk = []
    for i, c in enumerate(cams[::20]):
        p, walk_yaw, _ = cam_pose(c)
        walk.append(dict(name=f"w{i}", eye=[float(p[0]), float(p[1]), a.eye], yaw=walk_yaw, pitch=-0.1, fov_y=np.radians(90.0)))
    json.dump(walk, open(a.out / "walk.json", "w"))
    print(len(views), "views,", len(walk), "points on the walk")

    try:
        import mujoco
    except ImportError:
        print("no mujoco here: no robot poses")
        return
    m = mujoco.MjModel.from_binary_path(str(a.assets / "g1.mjb"))
    d = mujoco.MjData(m)
    if m.nkey:
        mujoco.mj_resetDataKeyframe(m, d, 0)
    d.qpos[0], d.qpos[1] = rx, ry
    q = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
    d.qpos[3:7] = q
    mujoco.mj_forward(m, d)
    # stand on z = 0: lowest point of any foot geom
    low = min(float(d.geom_xpos[g, 2] - m.geom_rbound[g]) for g in range(m.ngeom) if m.geom_bodyid[g] and m.geom_contype[g])
    print("lowest collision geom bound at z = %.3f" % low)
    poses = np.concatenate([d.xpos, d.xquat], 1).astype(np.float32)
    poses.tofile(a.out / "robot_poses.bin")
    print(m.nbody, "bodies; pelvis at", d.xpos[1].round(3))


if __name__ == "__main__":
    main()
