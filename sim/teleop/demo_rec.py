"""Record an episode as a demonstration for learning (docs/autonomy-plan.md, milestone 1): every DEMO_EVERY ticks
(10 Hz), what a robot would sense and what the expert commanded next.

    observation.image   the head camera, RGB 224 x 224, fovy 80 (fixed to the head over the pelvis)
    observation.state   per hand: wrist position (3), orientation quaternion (4), grip command (1), what it holds
                        (one-hot over GRIP_KINDS), grip force / its slip limit, press force (N / 50), reach (share of
                        the arm's length); then the stance's step along and toward the bed (2) and the torso lean (1)
    action              per hand: the commanded wrist position (3), quaternion (4), grip (1); the commanded step (2)

Saved as one compressed .npz per episode (images uint8, state and action float32, plus seed, world, task, success);
a converter to the LeRobot dataset format follows when we train with LeRobot.
"""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np

import scene as S

DEMO_EVERY = 3                      # ticks: 30 Hz physics -> 10 Hz samples
SIZE = 224
FOVY = 80.0
GRIP_KINDS = ("", "pillow", "case", "hem", "stack", "other")
GRIP_MODES = ("auto", "top", "duvet")   # the grip's mode: anything; the top layer only; a firm hold (welds the pillow)


def state_names() -> list[str]:
    out = []
    for s in S.HANDS:
        out += [f"{s}.pos.{a}" for a in "xyz"] + [f"{s}.quat.{a}" for a in "wxyz"] + [f"{s}.grip"]
        out += [f"{s}.holds.{k or 'nothing'}" for k in GRIP_KINDS] + [f"{s}.grip_load", f"{s}.press", f"{s}.reach"]
    return out + ["stance.dy", "stance.dx", "torso.lean"]


def action_names() -> list[str]:
    out = []
    for s in S.HANDS:
        out += [f"{s}.pos.{a}" for a in "xyz"] + [f"{s}.quat.{a}" for a in "wxyz"] + [f"{s}.grip"]
    out += ["step.dy", "step.dx"]
    return out + [f"{s}.mode.{m}" for s in S.HANDS for m in GRIP_MODES]


class DemoRecorder:
    def __init__(self, sc):
        self.sc = sc
        sc.m.vis.global_.fovy = FOVY
        self.r = mujoco.Renderer(sc.m, SIZE, SIZE)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.images, self.states, self.actions, self.t, self.skills = [], [], [], [], []

    def _camera(self):
        """The head: 0.55 m over the pelvis, looking at the mattress 0.45 m in front (follows the stance's steps)."""
        sc, cam = self.sc, self.cam
        st = sc.stance()
        head = st + np.array([0.05, 0.0, 0.55])
        look = np.array([st[0] + 0.45, st[1], sc.lay.mattress_top])
        v = look - head
        cam.lookat[:] = look
        cam.distance = float(np.linalg.norm(v))
        cam.azimuth = float(np.degrees(np.arctan2(v[1], v[0])))
        cam.elevation = float(np.degrees(np.arctan2(v[2], np.linalg.norm(v[:2]))))

    def state(self) -> np.ndarray:
        sc = self.sc
        hs = sc.hand_state()
        out = []
        for s in S.HANDS:
            i = sc.mocap[s]
            h = hs[s]
            kind = h.get("holding") or ""
            onehot = [1.0 if kind == k else 0.0 for k in GRIP_KINDS]
            if kind and kind not in GRIP_KINDS:
                onehot[-1] = 1.0
            lim = h.get("grip_limit") or 0.0
            out += list(sc.d.mocap_pos[i]) + list(sc.d.mocap_quat[i]) + [float(h.get("grip", 0))] + onehot
            out += [float(h.get("grip_force", 0.0)) / lim if lim else 0.0, float(h.get("press_force", 0.0)) / 50.0,
                    float((h.get("reach") or {}).get("out", 0.0))]
        out += [float(getattr(sc, "stance_dy", 0.0)), float(getattr(sc, "stance_dx", 0.0)),
                float(getattr(sc, "lean", 0.0)) / 45.0]
        return np.asarray(out, np.float32)

    def record(self, action_hands: dict, robot: dict, skill: str = ""):
        """Call after a tick with the action that tick was given (the expert's command)."""
        if self.sc.k % DEMO_EVERY:
            return
        self._camera()
        self.r.update_scene(self.sc.d, self.cam)
        self.images.append(self.r.render().copy())
        self.states.append(self.state())
        a = []
        for s in S.HANDS:
            h = action_hands[s]
            a += list(h["pos"]) + list(h["quat"]) + [float(h["grip"])]
        a += [float(robot.get("dy", 0.0)), float(robot.get("dx", 0.0))]
        for s in S.HANDS:                               # the grip's mode, one-hot (after the 18 of v1)
            mode = action_hands[s].get("mode", "auto")
            a += [1.0 if mode == m else 0.0 for m in GRIP_MODES]
        self.actions.append(np.asarray(a, np.float32))
        self.t.append(self.sc.t)
        self.skills.append(skill)                       # which part of the task (the expert's phase), "" if none

    def save(self, path: Path, meta: dict):
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {**meta, "stance0": [float(v) for v in self.sc.stance0()]}
        np.savez_compressed(path, images=np.asarray(self.images, np.uint8), state=np.asarray(self.states),
                            action=np.asarray(self.actions), t=np.asarray(self.t, np.float32),
                            skill=np.asarray(self.skills, dtype="U32"),
                            meta=json.dumps({**meta, "state_names": state_names(), "action_names": action_names(),
                                             "hz": S.HZ / DEMO_EVERY, "image": [SIZE, SIZE, 3], "fovy": FOVY}))
