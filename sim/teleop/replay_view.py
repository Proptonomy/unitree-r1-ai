"""Turn a saved episode into a file the game's page plays back (open the page with ?replay=<episode_id>): the scene
message and one frame per recorded row, in the server's frame format. Nothing is simulated again: the cloth, the
pillow, the score and the grips are the recorded ones; only the drawn fingers are posed again from the recorded wrists
and grips (HandViz is pure kinematics). The pillow is the scene's only moving body.

    sim/household/.venv/bin/python sim/teleop/replay_view.py <episode_dir> [--every 1]

Writes sim/teleop/app/public/replays/<episode_id>.json (gitignored), which Vite serves at /replays/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

import scene as S

OUT = Path(__file__).resolve().parent / "app" / "public" / "replays"


def build(ep: Path, every: int = 1) -> dict:
    meta = json.loads((ep / "meta.json").read_text())
    rows = [json.loads(line) for line in open(ep / "episode.jsonl")]
    sc = S.make_scene(meta["task"], edges=meta.get("edges", True))
    sc.reset(meta["task"], meta["seed"])
    hv = S.HandViz()
    hv.update(rows[0]["wrist"], {s: 0 for s in S.HANDS}, dt=1.0)
    msg, moving = S.scene_message(sc, hv)
    msg["kind"] = sc.kind
    scene_bodies = msg["bodies"][:len(moving[0])]
    assert all(n == "pillow1" or n.startswith("robot") for n in scene_bodies), f"can't pose {scene_bodies}"
    keys = {c: c.rstrip("0123456789") for c in sc.cloths}       # cloth name -> its recorded key (case1 -> case)
    top = sc.lay.mattress_top
    frames, first_success = [], None
    for i, r in enumerate(rows):
        hv.update(r["wrist"], {s: r["action"][s]["grip"] for s in S.HANDS})
        checklist = sc.update_steps(r["score"])
        if r["score"]["success"] and first_success is None:
            first_success = r["t"]
        if i % every and i != len(rows) - 1:
            continue
        b = []
        if any(n.startswith("robot") for n in scene_bodies):   # the robot's torso and arms from the recorded wrists
            for s in S.HANDS:
                sc.d.mocap_pos[sc.mocap[s]] = r["wrist"][s]["pos"]
            sc.stance_dy = float(r.get("stance_dy", 0.0))
            sc.stance_dx = float(r.get("stance_dx", 0.0))
            sc.pose_robot()
            mujoco.mj_kinematics(sc.m, sc.d)
        for nm in scene_bodies:
            if nm == "pillow1":
                b += list(np.round(r["pillow"], 4))
            else:
                k = sc.m.body(nm).id
                b += np.round(np.concatenate([sc.d.xpos[k], sc.d.xquat[k]]), 4).tolist()
        b += np.round(np.concatenate([hv.d.xpos[moving[1]], hv.d.xquat[moving[1]]], axis=1).ravel(), 4).tolist()
        hands = {}
        for s in S.HANDS:
            f = (r.get("forces") or {}).get(s, {})
            n = int(r["held"][s])
            hands[s] = {"holding": r["grip_kind"][s] if n else "", "cover_points": n, "duvet_points": 0,
                        "grip": int(r["action"][s]["grip"]), "height": round(r["wrist"][s]["pos"][2] - top, 3),
                        "grip_force": f.get("grip", 0.0), "press_force": f.get("press", 0.0), "grip_limit": None}
        frames.append({"type": "frame", "t": r["t"], "b": [float(v) for v in b], "f": {c: r[k] for c, k in keys.items()},
                       "score": r["score"], "held": r["held"],
                       "grip_kind": r["grip_kind"], "wrists": r["wrist"], "rtf": 1.0, "ack": 0, "hands": hands,
                       **checklist, "rec": {"rows": r["k"], "running": True, "first_success": first_success}})
    note = meta.get("note") or {}
    return {"meta": {k: meta.get(k) for k in ("episode_id", "task", "task_text", "seed", "start_state", "duration_s",
                                               "start_score", "end_score", "success", "first_success_t", "operators")}
            | {"strategy": note.get("strategy"), "settings": note.get("settings")},
            "scene": msg, "frames": frames}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("episode")
    ap.add_argument("--every", type=int, default=1, help="keep every n-th row (smaller file)")
    a = ap.parse_args()
    out = build(Path(a.episode), a.every)
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"{out['meta']['episode_id']}.json"
    p.write_text(json.dumps(out, separators=(",", ":")))
    print(f"{p} ({p.stat().st_size / 1e6:.1f} MB, {len(out['frames'])} frames)")


if __name__ == "__main__":
    main()
