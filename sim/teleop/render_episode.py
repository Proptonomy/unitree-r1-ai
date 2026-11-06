"""Render a saved teleop episode to an mp4: the recorded cloth, pillow and hands put into the scene frame by frame and
drawn with MuJoCo's offscreen renderer (nothing is simulated again).

    sim/household/.venv/bin/python sim/teleop/render_episode.py <episode_dir> [--out x.mp4] [--every 1]
        [--size 960x540] [--view robot|side|top]

Views: robot (from behind the standing robot's head, looking down at the bed), side (across the bed), top.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import mujoco
import numpy as np

import scene as S

L = S.L


def cameras(sc) -> dict:
    st = sc.stance() if hasattr(sc, "stance") else np.array([*sc.place()[:2], 0.8])
    look = np.array([sc.place()[0] + 0.1, sc.place()[1], S.L.SHEET_T + sc.lay.mattress_top])
    eye = {"robot": st + [-0.05, 0.0, 0.92], "side": look + [0.0, -1.7, 0.85], "top": look + [0.01, 0.0, 1.3]}
    return {k: (e, look) for k, e in eye.items()}


def set_cam(cam, eye, look):
    d = look - eye
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = look
    cam.distance = float(np.linalg.norm(d))
    cam.azimuth = float(np.degrees(np.arctan2(d[1], d[0])))
    cam.elevation = float(np.degrees(np.arcsin(d[2] / np.linalg.norm(d))))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("episode")
    ap.add_argument("--out")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--size", default="960x540")
    ap.add_argument("--view", default="robot", choices=["robot", "side", "top"])
    a = ap.parse_args()
    ep = Path(a.episode)
    meta = json.loads((ep / "meta.json").read_text())
    rows = [json.loads(line) for line in open(ep / "episode.jsonl")]
    sc = S.make_scene(meta["task"], threads=1)
    sc.reset(meta["task"], meta["seed"])
    m, d = sc.m, sc.d
    # the physics hands (a palm and a finger box each, invisible in the game: its page draws the fingers) shown in the
    # hands' colours: blue left, orange right
    # with the Dex5 hands (scene.HAND_MODEL) the robot's hands are drawn, their fingers closing with the grip
    dex = hasattr(sc, "finger_q")
    close = {s: 0.0 for s in S.HANDS}
    for s, rgba in (("left", [0.35, 0.64, 1.0, 0.95]), ("right", [1.0, 0.58, 0.25, 0.95])):
        for g in (sc.palm[s], sc.fingers[s]):
            m.geom_rgba[g] = (0, 0, 0, 0) if dex else rgba
            m.geom_group[g] = 0
    if a.view == "robot" and "g1_torso_link" in [m.body(i).name for i in range(m.nbody)]:
        # the robot view looks from behind the robot's head: its own torso would fill half the picture, so see-through
        tb = m.body("g1_torso_link").id
        for g in range(m.ngeom):
            if m.geom_bodyid[g] == tb and m.geom_group[g] == 2:
                m.geom_rgba[g] = (0.72, 0.73, 0.76, 0.18)
    W, H = (int(v) for v in a.size.split("x"))
    m.vis.global_.offwidth, m.vis.global_.offheight = max(W, m.vis.global_.offwidth), max(H, m.vis.global_.offheight)
    r = mujoco.Renderer(m, H, W)
    opt = mujoco.MjvOption()
    opt.geomgroup[1] = 0                                     # not the robot's outline (scene.CaseScene._robot_marker)
    cam = mujoco.MjvCamera()
    set_cam(cam, *cameras(sc)[a.view])
    out = Path(a.out or ep / f"{ep.name}-{a.view}.mp4")
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", str(30 / a.every), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                           str(out)], stdin=subprocess.PIPE)
    keys = {c: (c if c in rows[0] else c.rstrip("0123456789")) for c in sc.cloths}
    for i, row in enumerate(rows):
        if i % a.every:
            continue
        L.apply(m, d, {**{c: np.asarray(row[k]).reshape(-1, 3).tolist() for c, k in keys.items()},
                       "pillow1": [row["pillow"][:3], row["pillow"][3:]]})
        for s in S.HANDS:
            d.mocap_pos[sc.mocap[s]] = row["wrist"][s]["pos"]
            d.mocap_quat[sc.mocap[s]] = row["wrist"][s]["quat"]
        if hasattr(sc, "pose_robot"):                        # the arms and torso where the wrists are
            sc.stance_dy = float(row.get("stance_dy", 0.0))
            sc.stance_dx = float(row.get("stance_dx", 0.0))
            sc.pose_robot()
        if dex:                                              # fingers from the grip (not recorded): ~0.2 s to close
            for s in S.HANDS:
                g = float(row["action"][s]["grip"])
                close[s] += float(np.clip(g - close[s], -a.every / 30 / 0.2, a.every / 30 / 0.2))
                d.qpos[sc.finger_q[s]] = S.dex5.hand_pose(s, close[s])
        mujoco.mj_forward(m, d)
        r.update_scene(d, cam, opt)
        img = r.render()
        ff.stdin.write(np.ascontiguousarray(img).tobytes())
    ff.stdin.close()
    ff.wait()
    print(out, f"{len(rows) // a.every} frames")


if __name__ == "__main__":
    main()
