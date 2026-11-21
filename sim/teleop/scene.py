"""The teleop game's physics: one duvet and its cover on the mattress (linen.py's side model, the same cloth, contact and
start states the robots are tested in), and two floating hands a person steers.

Each hand is a mocap "wrist" (`<side>_wrist_yaw_link`, the frame manip.py and dex5.py use: the hand points along +x,
the palm faces -y on the left hand and +y on the right) with one box for the palm that touches the cloth, so a hand
can press and flatten it. Its fingers are not simulated: they are drawn (dex5.hand_pose between open and pinch) from a
second, kinematics-only model (HandViz). Cloth is held as on the robots, with manip.Pinch: closing the hand connects
the cloth points near its grasp point (dex5.GRASP) to the wrist, and they slide past the grip's force limit.

The game advances in ticks of exactly 1/30 s of simulated time (8 or 9 steps of the 4 ms timestep), each with one
action: per hand a target wrist pose and a grip command. The target is limited per tick (speed, height over the
mattress) by a pure function of the state and the action, so re-running the recorded actions from the same start
reproduces the episode (replay.py checks it).

    .venv/bin/python ../teleop/scene.py --speed      # real-time factor with the hands in, both tasks
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import sys
from pathlib import Path

import mujoco
import numpy as np

HOUSEHOLD = Path(__file__).resolve().parents[1] / "household"
sys.path.insert(0, str(HOUSEHOLD))

import apartment as A  # noqa: E402
import bags  # noqa: E402
import dex5  # noqa: E402
import linen as L  # noqa: E402
import manip  # noqa: E402
import stream  # noqa: E402

HANDS = ("left", "right")
HZ = 30
DT = 0.004
# the pillow tasks first: the smaller warm-up before the duvet (T cycles in this order)
TASKS = {"case_off": "take the pillow out of its case", "case_on": "put the case on the pillow",
         "case_on_started": "finish putting the case on (the pillow's end already in)",
         "cover_on": "put the cover on the duvet", "cover_off": "take the cover off the duvet",
         "case_swap": "take the old case off the pillow and put the new one on"}
# the bag's share of what is inside it (>= for _on, <= for _off): the cover's share of the duvet's length
# (bags.covered), the case's of the pillow's (bags.enclosed, in the pillow's frame)
SUCCESS = {"cover_on": 0.9, "cover_off": 0.1, "case_on": 0.9, "case_off": 0.1, "case_on_started": 0.9,
           "case_swap": 0.9}      # case_swap: the new case's share; the old one must be off (<= case_off's)
# the pillow tasks also need bags.area_enclosed (cells over the pillow with case above and below): >= 0.8 on, <= 0.1
# off (since VERSION 9; the slice score alone passed a case pulled sideways)
CASE_AREA = (0.8, 0.1)
STARTED_DRAG = 0.786  # case_on_started: the fully-on case is drawn this share of the pillow's length toward the head
                      # (0.55 m of linen.S's 0.70 m pillow left ~42 % in; a fixed 0.55 m pulled FOAM's case clean off)


def putting_on(task: str) -> bool:
    """Is the score's bag going on? (case_swap's score follows the new case.)"""
    return "_on" in task or task == "case_swap"
ON_BED = 0.8                                       # and at least this share of the duvet (the pillow: all) on the bed
CACHE = L.CACHE.parent / "teleop"
VERSION = 13          # bump when the scene or the start states change (part of the start-state cache key)

ROBOT_PACE = os.environ.get("R1AI_ROBOT_PACE", "").lower() in ("1", "true", "yes")
PALM_HALF = (0.055, 0.022, 0.048) if ROBOT_PACE else (0.05, 0.012, 0.042)    # bulky robot hand (~9.6 cm wide x 4.4 cm thick) vs thin default
PALM_POS = (0.085, 0.03, 0.0)       # palm box centre in the wrist frame (y sign flips to the palm side per hand)
# the open hand's fingers, straight ahead of the palm (Dex5 fingers ~9 cm); they touch the cloth while the hand is
# open (closed, they curl to the grasp point and hold through the pinch)
FINGERS_HALF = (0.050, 0.014, 0.045) if ROBOT_PACE else (0.045, 0.008, 0.04)
FINGERS_POS = (0.18, 0.026, 0.0)
# the hands: "dex5" (the robot's five-finger hands, physical) or "boxes" (a palm and a finger box, as before)
HAND_MODEL = os.environ.get("R1AI_HANDS", "dex5")
# the arms: "g1" (the G1's meshes on its own joints, by inverse kinematics) or "capsules" (as before)
ARM_MODEL = os.environ.get("R1AI_ARMS", "g1")
G1_HAND_KP, G1_HAND_KD = 2.0, 0.05      # g1.HAND_KP / HAND_KD: the Dex hands' PD gains on the bench
HAND_R = 0.024 if ROBOT_PACE else 0.016   # bulky robot hand edge capsules (4.8 cm dia) keep left/right hands from overlapping
MAX_SPEED = 0.50 if ROBOT_PACE else 1.5   # m/s wrist speed limit (0.50 m/s realistic humanoid wrist under load vs 1.5 m/s mouse)
MAX_TURN = 2.4 if ROBOT_PACE else 6.0     # rad/s
CLEAR = 0.012         # m the palm's lowest corner stays above the mattress (the cloth lies on it)
GRIP_R = {"hem": 0.22, "cover": 0.14, "duvet": 0.25}   # duvet: duvet_cover's hold_r (its grid is ~0.25 x 0.2 m)
GRIP_PTS = {"hem": 6, "cover": 4, "duvet": 4}
# A grip takes only cloth the hand can reach: a point counts when the straight line from the palm's centre (or from
# the fingertips, if no cloth lies between them and the palm) to it crosses no other cloth (the last LOS_MARGIN m before it excepted: its own neighbourhood). The palm is the viewpoint
# because it stays outside the cloth (it touches it, and PRESS bounds how far it can be pushed in); the grasp point,
# 8 cm under a palm-down hand, is inside the stack whenever the palm rests on it. Through-cloth grips (the duvet held
# through a cover that stays free: "through_cloth_v1", the first rule) are not possible with a real hand.
GRIP_RULE = "line_of_sight_v2"
LOS_MARGIN = 0.015
PRESS = 0.005         # m the palm's lowest corner may go below the first cloth surface under the palm's centre
# N a hand presses at most: past it, the hand gives (rises) until it presses less (a surface that gives, a pillow
# sinking into the mattress, let the depth limit ratchet down a tick at a time: 1660 N on the pillow in 1.3 s; only
# stopping the descent still left 290 N, measured)
PRESS_MAX = 40.0
GRIP_KINDS = {"hem": "the cover's opening", "cover": "the cover", "duvet": "the duvet",
              "stack": "cover + duvet under it"}
# The task's checklist ("action points"), ticked from the sim state each tick (Scene.update_steps). A step stays done
# once done, except the score steps (covered / uncovered), which follow the live score; "save" is the operator's.
STEPS = {
    "cover_on": [("hold_duvet", "Hold the duvet: where it is bare, or from inside the opening"),
                 ("take_opening", "Take the cover's opening"),
                 ("open_mouth", "Open the mouth: lift the opening's top layer"),
                 ("pull_along", "Pull the cover along the duvet, re-grip as needed"),
                 ("covered", "Cover on 90 % of the duvet, the duvet on the bed"),
                 ("save", "Save the episode (Enter)")],
    "cover_off": [("hold_duvet", "Hold the duvet: from inside the opening, or where it is bare"),
                  ("take_closed_end", "Take the cover near its closed end"),
                  ("pull_off", "Pull the cover off the duvet"),
                  ("uncovered", "Cover on 10 % or less, the duvet on the bed"),
                  ("save", "Save the episode (Enter)")],
    "case_off": [("hold_case_end", "Hold the case near its closed end"),
                 ("reach_in", "Reach into the case through its opening"),
                 ("take_pillow", "Take the pillow"),
                 ("pull_out", "Pull the pillow out of the case (or the case off it)"),
                 ("uncovered", "Case on 10 % or less of the pillow, the pillow on the bed"),
                 ("save", "Save the episode (Enter)")],
    "case_on_started": [("take_opening", "Take the case's opening"),
                        ("open_mouth", "Open the mouth: lift the opening's top layer"),
                        ("pull_over", "Pull the case over the pillow"),
                        ("covered", "Case on 90 % of the pillow, the pillow on the bed"),
                        ("save", "Save the episode (Enter)")],
    "case_on": [("take_opening", "Take the case's opening"),
                ("open_mouth", "Open the mouth: lift the opening's top layer"),
                ("pull_over", "Pull the case over the pillow"),
                ("covered", "Case on 90 % of the pillow, the pillow on the bed"),
                ("save", "Save the episode (Enter)")],
    "case_swap": [("hold_case_end", "Hold the old case near its closed end"),
                  ("old_off", "Take the old case off: the pillow bare"),
                  ("take_opening", "Take the new case's opening"),
                  ("pull_over", "Work the new case onto the pillow"),
                  ("covered", "New case on 90 % of the pillow, the pillow on the bed"),
                  ("save", "Save the episode (Enter)")]}
PILLOW_REACH = 0.06   # m from the grasp point to the pillow's surface: the fingers can take it
TIP_REACH = 0.03      # ... or from the open hand's straight fingertips (the far end of the finger box), which touch
                      # the pillow first when the hand comes at it fingers first (a pitched hand into the opening)
# N: a hand holding the pillow through its case holds the pillow (welded) but the case only by friction between the
# fingers and the pillow: pulled harder than this, the case slides out from under the hand (how people strip a
# pillow: hold it through the case, pull the case off by its open end). The fist's 40 N pinned the case with it.
STACK_SLIP_N = 12.0
# N a hand holds the rigid pillow with (a weld has no limit of its own: two hands welded to it and moving apart
# pulled 4.5 kN, measured); past it the pillow slides in the hand (re-held where it is now)
PILLOW_SLIP_N = 60.0
CASE_GAP = 0.03       # case_on: the case lies this far beyond the pillow's end, its opening toward it (0.15 until
                      # VERSION 9: the case's far end then lay out of the robot's reach)
MOUTH_OPEN = 0.05     # m the opening's height (top layer over bottom layer, medians) has grown since the start: open
# (at rest it is already 0.087 m in cover_on's start, 0.113 m in cover_off's: measured, so it is relative)
GAIN = 0.15           # pull_along: the cover's share gained since the start
LOSS = 0.30           # pull_off: the share lost since the start
CLOSED_ROWS = 3       # take_closed_end: cover points in the last rows of the grid (the closed end's ~0.5 m)


def palm_down_quat(side: str, yaw: float = np.pi / 2, roll: float = 0.0) -> np.ndarray:
    """Palm down, fingers toward `yaw` (default +y, the head of the bed); `roll` tilts the palm about the fingers' axis
    (+ turns the thumb side up). Same convention as pillow_bench.Bench.palm_down_quat."""
    r = (np.pi / 2 if side == "left" else -np.pi / 2) + (roll if side == "left" else -roll)
    q_roll = np.array([np.cos(r / 2), np.sin(r / 2), 0, 0])
    q_yaw = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
    q = np.zeros(4)
    mujoco.mju_mulQuat(q, q_yaw, q_roll)
    return q


def _quat_mat(q) -> np.ndarray:
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, float))
    return R.reshape(3, 3)


def _slerp(a: np.ndarray, b: np.ndarray, u: float) -> np.ndarray:
    a, b = np.asarray(a, float), np.asarray(b, float)
    dot = float(a @ b)
    if dot < 0:
        b, dot = -b, -dot
    if dot > 0.9995:
        q = a + u * (b - a)
        return q / np.linalg.norm(q)
    th = np.arccos(dot)
    return (np.sin((1 - u) * th) * a + np.sin(u * th) * b) / np.sin(th)


def _angle(a, b) -> float:
    return float(2 * np.arccos(min(1.0, abs(float(np.dot(a, b))))))


# The linen the game uses (linen.Spec): one duvet and its cover, centred on the bed; the pillow tasks' pillow and case.
SPEC = L.NORDIC
# the pillow and case: linen.S's (the robots' pillowcase), at friction 0.5 instead of linen.CASE_FRICTION's 0.8 (real
# cotton on pillow ticking ~0.4-0.6). At 0.8 the case clung to the pillow: a hand on the closed end slid at its 40 N
# limit and the case came along (inside 1.0 after a 0.4 m pull); at 0.5 one stroke with the hands moving 0.45 m apart
# takes the pillow out (inside 0.0, on the bed). A roomier case (0.60 m) did worse (sim/teleop/case_bench.py)
# R1AI_PILLOW=foam|foam_long|fluffy|fluffy_long: short-side hotel opening (default) vs long-side domestic opening
_PILLOW_PRESETS = {
    "foam": L.FOAM,
    "short": L.FOAM,
    "foam_long": L.FOAM_LONG,
    "long": L.FOAM_LONG,
    "fluffy": L.FLUFFY,
    "fluffy_long": L.FLUFFY_LONG,
}
CASE_SPEC = dataclasses.replace(_PILLOW_PRESETS.get(os.environ.get("R1AI_PILLOW", "foam").lower(), L.FOAM), case_friction=0.5)
# (since VERSION 8: linen.FOAM, the pillow and case of the human demonstrations, docs/human-demos.md: a rounded foam
# pillow and a fine, self-colliding case the pillow cannot pass through; it was linen.S's box and 6 x 8 case)


# The robot whose reach the hands are held to (CaseScene): a Unitree G1 standing at the bed's long side, facing across
# it, its pelvis 10 cm from the mattress's edge. Measured on the household model (sim/household/sim.py, standing):
# pelvis 0.79 m high, shoulders 0.292 m above it and 0.20 m apart, shoulder to wrist_yaw_link 0.387 m (0.202 upper
# arm, 0.101 + 0.084 forearm and wrist). It may bend forward at the hips and waist up to LEAN_MAX, which carries the
# shoulders toward the bed. A wrist target past the arm's length from every shoulder position on that arc is pulled
# back onto it. The hands are the teleop game's (their wrist is the G1's wrist_yaw_link), the fingers reach ~0.1 m
# further. Standing upright the G1's wrists get no lower than 0.70 m, so the 0.55 m mattress needs the bend.
ROBOT = {"name": "g1", "pelvis_z": 0.79, "torso": 0.292, "shoulder_dy": 0.10, "arm": 0.387, "lean_max_deg": 45.0,
         "pelvis_from_edge": 0.10, "pelvis_min": 0.05, "pelvis_max": 0.25, "step_max": 0.80, "step_speed": 0.25,
         # the arms as bodies that collide with the cloth and the pillow (scene VERSION 11): the G1's upper arm and
         # forearm + wrist (household model, measured), capsule radii as its links; the elbow solved each tick from
         # the shoulder and the wrist, outward and down where it can; over the bed it stays elbow_clear above the
         # mattress, and a wrist that would need it lower is held higher (the height limit)
         "upper": 0.202, "fore": 0.185, "r_upper": 0.045, "r_fore": 0.04, "r_torso": 0.10, "elbow_clear": 0.05,
         # self-collision (kinematic: MuJoCo doesn't collide two mocap bodies): the wrists at least hand_gap apart, and
         # an arm whose links would touch the other arm's is moved out to its own side (the user saw both hands in
         # one place and the arms through each other)
         "hand_gap": 0.0}   # 0: off (0.14 before the hands had shapes; it stopped the put-on's last strokes)
# The robot may side-step along the bed's edge (as a person does between taking the old case off and putting the new
# one on): action["robot"] = {"dy": m}, at most step_max from where it started, at step_speed m/s.


def _support(lay, spec):
    """The side model's support (linen._side_model): the mattress with the frame, headboard and wall, and one duvet
    + cover centred on the bed, high enough that the cover's bottom layer starts clear of the mattress."""
    cx, cy = lay.bed_center
    bw, bl = lay.bed_size
    z = lay.mattress_top + L.SHEET_T + max(0.06, spec.cover_gap + spec.cover_radius + 0.015, spec.duvet_radius + 0.02)
    return {"half": [bw / 2, bl / 2, (lay.mattress_top + L.SHEET_T) / 2], "center": [cx, cy], "wall_y": lay.room[1],
            "places": [[cx, cy - 0.03, round(z, 4)]], "ids": [1]}


class Scene:
    """One episode's physics. reset(task, seed) puts the start state in; tick(action) advances 1/30 s."""

    def __init__(self, threads: int = 0, edges: bool = True, iterations: int | None = None):
        """edges: keep the cloth's own edge constraints on (linen VERSION 21, as the robots' scenes now run). With them
        on, a pulled cover dragged its duvet along 1:1 and never went further on (the docs' bench stroke: 0.56 stays
        0.56 over 5 strokes); off (the cloth before VERSION 21) the same strokes put it on in 4 (measured, teleop)."""
        self.edges = edges
        self.threads = threads
        self.lay = A.L
        self.spec = SPEC
        s = self._model_spec()
        sgn = {"left": -1.0, "right": 1.0}
        for side in HANDS:
            w = s.worldbody.add_body(name=f"{side}_wrist_yaw_link", mocap=True, pos=[0, 0, 2.0])
            w.add_site(name=f"{side}_grasp", pos=list(dex5.GRASP[side]), size=[0.012, 0, 0], rgba=[1, 0.2, 0.2, 0])
            # the palm: touches the cloth (contype 2 / conaffinity 3), not the bed (mocap bodies are static anyway);
            # soft, so a hand pressed onto the cloth on the mattress squeezes it rather than flinging it
            w.add_geom(name=f"{side}_palm", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(PALM_HALF),
                       pos=[PALM_POS[0], sgn[side] * PALM_POS[1], PALM_POS[2]], contype=1, conaffinity=2,
                       solref=[0.02, 1], friction=[0.9, 0.01, 0.001], rgba=[0.8, 0.6, 0.5, 0.0])
            w.add_geom(name=f"{side}_fingers", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(FINGERS_HALF),
                       pos=[FINGERS_POS[0], sgn[side] * FINGERS_POS[1], FINGERS_POS[2]], contype=1, conaffinity=2,
                       solref=[0.02, 1], friction=[0.9, 0.01, 0.001], rgba=[0.8, 0.6, 0.5, 0.0])
        if HAND_MODEL == "dex5":
            # the robot's Dex5-1 hands on the wrists, physically: 20 PD-driven finger joints each (dex5.graft, as on
            # the G1 and R1 bench), their collision hulls touching the cloth and the pillow while the hand is open.
            # The palm and finger boxes above stay as the geometry the limits and grips compute with, colliding with
            # nothing (the user: the flat box hands passed for hands; replace them with robot hands with fingers)
            dex5.graft(s, "g1")
        for c in self.cloths:
            manip.add_pinch_constraints(s, c, self._nvert(s, c))
        self._extra_spec(s)
        self.m = s.compile()
        # colours for the page (the side model has none): bed, frame, wall, floor
        for g, rgba in (("support", (0.93, 0.92, 0.88, 1)), ("frame", (0.55, 0.40, 0.28, 1)),
                        ("headboard", (0.55, 0.40, 0.28, 1)), ("wall", (0.86, 0.85, 0.82, 1))):
            self.m.geom_rgba[self.m.geom(g).id] = rgba
        self.m.geom_rgba[0] = (0.62, 0.56, 0.5, 1)      # the floor plane
        iterations = iterations if iterations is not None else self.ITERATIONS
        if iterations:          # the solver's iteration cap (the side model's is 30): fewer is faster, see the docs
            self.m.opt.iterations = int(iterations)
        self.d = mujoco.MjData(self.m)
        if threads:
            mujoco.mju_threadpool(self.d, threads)
        self.pinch = manip.Pinch(self.m, list(self.cloths))
        self.mocap = {side: int(self.m.body(f"{side}_wrist_yaw_link").mocapid[0]) for side in HANDS}
        self.palm = {side: self.m.geom(f"{side}_palm").id for side in HANDS}
        self.fingers = {side: self.m.geom(f"{side}_fingers").id for side in HANDS}
        self.hand_geoms = {side: [self.palm[side], self.fingers[side]] for side in HANDS}   # what touches the cloth
        self.close = {side: 0.0 for side in HANDS}
        if HAND_MODEL == "dex5":
            for side in HANDS:
                hulls = [g for g in range(self.m.ngeom) if self.m.geom_group[g] == 3
                         and self.m.body(self.m.geom_bodyid[g]).name.startswith(f"{side}_hand_")]
                for g in self.hand_geoms[side]:         # the boxes: geometry only now
                    self.m.geom_contype[g] = self.m.geom_conaffinity[g] = 0
                    self.m.geom_rgba[g] = (0, 0, 0, 0)
                for g in hulls:                         # the hand's own hulls: friction and softness of the boxes
                    self.m.geom_friction[g] = (0.9, 0.01, 0.001)
                    self.m.geom_solref[g] = (0.02, 1)
                self.hand_geoms[side] = hulls
            jid = lambda side, j: mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_hand_{j}_joint")
            self.finger_q = {side: [self.m.jnt_qposadr[jid(side, j)] for j in dex5.JOINTS] for side in HANDS}
            self.finger_v = {side: [self.m.jnt_dofadr[jid(side, j)] for j in dex5.JOINTS] for side in HANDS}
            self.finger_a = {side: [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{side}_hand_{j}")
                                    for j in dex5.JOINTS] for side in HANDS}
        size, count, gap = self._bag_dims()
        _, _, top, bot = bags.bag_points(size, count, gap)
        self.cover_top = sorted(set(top.ravel().tolist()))
        self.cover_bot = sorted(set(bot.ravel().tolist()))
        self.hem = bags.opening(count)
        self.hem_top = [v for v in self.hem if v in set(top[:, 0].tolist())]
        self.hem_bot = [v for v in self.hem if v in set(bot[:, 0].tolist())]
        self.cover_row = np.zeros(int(max(top.max(), bot.max())) + 1, int)    # vertex -> row (0 opening .. closed end)
        for grid in (top, bot):
            for (i, j), v in np.ndenumerate(grid):
                self.cover_row[v] = j
        self.cover_rows = int(top.shape[1])
        self._flex = {c: mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_FLEX, c) for c in self.cloths}
        self.tris = {}       # cloth -> triangles (vertex indices in that cloth)
        for c, f in self._flex.items():
            a, n = self.m.flex_elemdataadr[f], self.m.flex_elemnum[f]
            self.tris[c] = self.m.flex_elem[a:a + 3 * n].reshape(-1, 3).copy()
        self.task, self.seed, self.k = self.TASKS[0], 0, 0

    # the duvet and its cover (CaseScene: the pillow and its case)
    kind = "cover"
    bag, inner = "cover1", "duvet1"
    cloths = ("duvet1", "cover1")
    TASKS = ("cover_on", "cover_off")
    # the solver's iterations: 20 settles flat and the honest player still wins (0.40 -> 0.92 in 8 strokes); at 15 it
    # stalled at 0.70-0.77 in 22; 20 runs ~15-80 % faster than the side model's 30 (measured, cloth_bench, 2026-11-03)
    ITERATIONS = 20

    def _model_spec(self):
        return L._side_model("cover", self.spec, _support(self.lay, self.spec))

    def _extra_spec(self, s):
        pass

    def _bag_dims(self):
        return self.spec.cover_size, self.spec.cover_count, self.spec.cover_gap

    def place(self) -> list:
        return _support(self.lay, self.spec)["places"][0]

    @staticmethod
    def _nvert(s, c: str) -> int:
        return sum(1 for b in s.bodies if b.name.startswith(c + "_") and b.name[len(c) + 1:].isdigit())

    # ---- start states ---------------------------------------------------------------------------------------------
    def _off_state(self) -> dict:
        """cover_off: the cover fully on (the side model builds it that way), settled 10 s; cached. (After 3 s the
        duvet was still rising inside the cover, 0.6 -> 0.9 m over 10 s; at 10 s the cloth moves < 0.03 m/s,
        measured; the duvet stays humped, see docs/teleop-game.md.)"""
        key = hashlib.sha1(json.dumps([VERSION, L.VERSION, self.spec.__dict__, _support(self.lay, self.spec), self.edges,
                                       bags.BAG_FRICTION, bags.EDGE_SOLREF], sort_keys=True,
                                      default=list).encode()).hexdigest()[:16]
        path = CACHE / f"cover_off-{key}.json"
        if path.exists():
            return json.loads(path.read_text())
        mujoco.mj_resetData(self.m, self.d)
        self._constraints()
        self._park()
        for _ in range(int(10.0 / DT)):
            mujoco.mj_step(self.m, self.d)
        out = {c: self.cloth(c).round(5).tolist() for c in self.cloths}
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out))
        return out

    def _on_state(self) -> dict:
        """cover_on: linen's started cover (its side simulation, _prepare_side: the cover fully on, the duvet held
        flat, the opening dragged back until `started` of it is covered), for the centred duvet; cached."""
        sup = _support(self.lay, self.spec)
        key = hashlib.sha1(json.dumps([VERSION, L.VERSION, self.spec.__dict__, sup, bags.BAG_FRICTION,
                                       bags.EDGE_SOLREF], sort_keys=True, default=list).encode()).hexdigest()[:16]
        path = CACHE / f"cover_on-{key}.json"
        if path.exists():
            return json.loads(path.read_text())
        out = L._prepare_side("cover", self.lay, self.spec, sup)
        out = {k: v for k, v in out.items() if k in ("duvet1", "cover1")}
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out))
        return out

    def start_state(self, task: str, seed: int) -> dict:
        st = self._off_state() if task.endswith("_off") else self._on_state()
        if seed:
            # the whole stack moved a little on the bed: up to 6 cm and 4 degrees (seed 0: as prepared)
            r = np.random.default_rng(seed)
            dx, dy = r.uniform(-0.06, 0.06, 2)
            a = np.radians(r.uniform(-4, 4))
            c = np.asarray(self.place(), float)
            R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
            out = {}
            for k, v in st.items():
                if k in self.cloths:
                    out[k] = ((np.asarray(v) - c) @ R.T + c + [dx, dy, 0]).tolist()
                else:                       # a rigid body: [pos, quat]
                    pos = (np.asarray(v[0]) - c) @ R.T + c + [dx, dy, 0]
                    qz = np.zeros(4)
                    mujoco.mju_mulQuat(qz, np.array([np.cos(a / 2), 0, 0, np.sin(a / 2)]), np.asarray(v[1], float))
                    out[k] = [pos.tolist(), qz.tolist()]
            st = out
        return st

    def _constraints(self):
        L.helpers_off(self.m, self.d)
        if not self.edges:
            self.d.eq_active[self.m.eq_type == mujoco.mjtEq.mjEQ_FLEX] = 0

    def _park(self):
        cx, cy = self.lay.bed_center
        x0 = self.place()[0]
        for side, dx in (("left", -0.25), ("right", 0.25)):
            self.d.mocap_pos[self.mocap[side]] = [x0 + dx, cy - 1.25, self.lay.mattress_top + 0.35]
            self.d.mocap_quat[self.mocap[side]] = palm_down_quat(side)
        self._park_reach()

    def _park_reach(self):
        """CaseScene: the hands in front of the robot instead (Scene's parking spot is out of its reach)."""

    def reset(self, task: str | None = None, seed: int = 0):
        task = task or self.TASKS[0]
        assert task in self.TASKS, task
        self.task, self.seed, self.k = task, int(seed), 0
        st = self.start_state(task, seed)
        mujoco.mj_resetData(self.m, self.d)
        self._constraints()
        for side in HANDS:
            self.pinch.held[side] = []
            self.palm_contact(side, True)
        self.close = {side: 0.0 for side in HANDS}      # the Dex5 fingers open (mj_resetData put them at 0)
        self.welded = {side: False for side in HANDS}
        self.ball = {side: False for side in HANDS}
        if hasattr(self, "stance_dy"):
            self.stance_dy = self.stance_dx = 0.0
        self._park()
        L.apply(self.m, self.d, st)
        self.grip = {side: 0.0 for side in HANDS}
        self.grip_kind = {side: "" for side in HANDS}
        self.start_score = self.score()
        self.done = {k: False for k, _ in STEPS[task]}
        self.mouth0 = self.mouth()

    def home(self) -> dict:
        """The parked hands as an action (the client's starting targets)."""
        return {side: {"pos": self.d.mocap_pos[self.mocap[side]].tolist(),
                       "quat": self.d.mocap_quat[self.mocap[side]].tolist(), "grip": 0, "mode": "auto"}
                for side in HANDS}

    # ---- one tick -------------------------------------------------------------------------------------------------
    def limit(self, side: str, pos, quat) -> tuple[np.ndarray, np.ndarray]:
        """The target the wrist may reach this tick: at most MAX_SPEED / MAX_TURN from where it is, and the palm's
        lowest corner above the mattress (or the floor off the bed)."""
        i = self.mocap[side]
        p0, q0 = self.d.mocap_pos[i].copy(), self.d.mocap_quat[i].copy()
        q = np.asarray(quat, float)
        q = q / (np.linalg.norm(q) or 1.0)
        ang = _angle(q0, q)
        if ang > MAX_TURN / HZ:
            q = _slerp(q0, q, MAX_TURN / HZ / ang)
        p = np.asarray(pos, float)
        step = p - p0
        n = float(np.linalg.norm(step))
        if n > MAX_SPEED / HZ:
            p = p0 + step * (MAX_SPEED / HZ / n)
        p = self.clamp_reach(side, p)
        if self.forces(side)["press_force"] > PRESS_MAX:
            p[2] = max(p[2], p0[2] + 0.003)        # too hard: the hand gives, 3 mm a tick, until it is under it
        R = _quat_mat(q)
        R0 = _quat_mat(q0)
        sg = -1.0 if side == "left" else 1.0
        cx, cy = self.lay.bed_center
        bw, bl = self.lay.bed_size
        over_bed = abs(p[0] - cx) < bw / 2 + 0.1 and abs(p[1] - cy) < bl / 2 + 0.1
        corners = np.array([[a, b, e] for a in (-1, 1) for b in (-1, 1) for e in (-1, 1)])
        boxes = [(PALM_POS, PALM_HALF)] + ([(FINGERS_POS, FINGERS_HALF)] if not self.grip[side] else [])
        lift = 0.0
        for pos_b, half_b in boxes:
            off = np.array([pos_b[0], sg * pos_b[1], pos_b[2]])
            c = R @ off
            pts = c + (corners * half_b) @ R.T
            # the box's centre and its four lowest corners each stay above the mattress (or the floor) and above
            # the first surface under them (cloth; CaseScene: the pillow's top too), looking down from where the box
            # is now (from the target, a target already deep in the stack would look past the top layer); a held
            # cloth hangs from the fingers, below the palm, so it doesn't stop the hand
            low = pts[np.argsort(pts[:, 2])[:4]]
            here = p0 + R0 @ off
            for o in [c] + list(low):
                floor = (self.lay.mattress_top if over_bed else 0.0) + CLEAR
                z_s = self.surface_below(np.array([p[0] + o[0], p[1] + o[1],
                                                   max(here[2] + o[2] - c[2], p[2] + o[2]) + 0.005]))
                if z_s is not None:
                    floor = max(floor, z_s - PRESS)
                lift = max(lift, floor - (p[2] + o[2]))
        p[2] += lift
        return p, q

    def surface_below(self, x) -> float | None:
        """Height of the first cloth surface (triangle mid-surface) straight below the point x, or None."""
        best = None
        for c, T in self.tris.items():
            P = self.cloth(c)
            A, B, C = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
            # barycentric coordinates of x's (x, y) in each triangle's projection
            v0, v1, v2 = (B - A)[:, :2], (C - A)[:, :2], x[:2] - A[:, :2]
            den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
            ok = np.abs(den) > 1e-9
            den = np.where(ok, den, 1.0)
            b1 = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den
            b2 = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
            inside = ok & (b1 >= 0) & (b2 >= 0) & (b1 + b2 <= 1)
            z = A[:, 2] + b1 * (B - A)[:, 2] + b2 * (C - A)[:, 2]
            z = z[inside & (z < x[2])]
            if len(z) and (best is None or z.max() > best):
                best = float(z.max())
        return best

    def tick(self, action: dict) -> dict:
        """action: side -> {pos [3], quat [4] (w x y z), grip 0|1, mode 'auto'|'duvet'}. Returns what was applied."""
        m, d = self.m, self.d
        applied = {}
        p0 = {s: d.mocap_pos[self.mocap[s]].copy() for s in HANDS}
        q0 = {s: d.mocap_quat[self.mocap[s]].copy() for s in HANDS}
        for side in HANDS:
            a = action.get(side) or {}
            p, q = self.limit(side, a.get("pos", p0[side]), a.get("quat", q0[side]))
            applied[side] = (p, q)
            # the next hand's limit sees this one where it goes (CaseScene keeps the arms apart: checked against where
            # it was, they crossed in 16 of 1786 frames); the steps below move both from p0 anyway
            d.mocap_pos[self.mocap[side]] = p
        n = int(round((self.k + 1) / HZ / DT)) - int(round(self.k / HZ / DT))
        for j in range(1, n + 1):
            u = j / n
            for side in HANDS:
                d.mocap_pos[self.mocap[side]] = p0[side] + u * (applied[side][0] - p0[side])
                d.mocap_quat[self.mocap[side]] = _slerp(q0[side], applied[side][1], u)
            if j == 1:
                mujoco.mj_forward(m, d)     # grasp sites where the hand is now, for the grip below
                for side in HANDS:
                    a = action.get(side) or {}
                    self._grip(side, float(a.get("grip", 0)) > 0.5, a.get("mode", "auto"))
            if HAND_MODEL == "dex5":
                self._fingers(action)
            mujoco.mj_step(m, d)
            self.pinch.slip(d)
            self.slip_inner()
        self.k += 1
        return {s: {"pos": applied[s][0].round(5).tolist(), "quat": applied[s][1].round(6).tolist()} for s in HANDS}

    def _grip(self, side: str, closed: bool, mode: str):
        if closed and not self.grip[side]:
            self.grip_kind[side] = self.grab(side, mode)
        elif not closed and self.grip[side]:
            self.pinch.open(self.d, side)
            self.release_inner(side)
            self.grip_kind[side] = ""
        self.grip[side] = 1.0 if closed else 0.0
        self.palm_contact(side, not closed)

    def _fingers(self, action: dict):
        """The Dex5 fingers toward open or the pinch (dex5.hand_pose), closing in ~0.2 s, by the hands' PD law."""
        d = self.d
        for side in HANDS:
            g = float((action.get(side) or {}).get("grip", 0) > 0.5)
            self.close[side] += float(np.clip(g - self.close[side], -DT / 0.2, DT / 0.2))
            q = dex5.hand_pose(side, self.close[side])
            tau = G1_HAND_KP * (q - d.qpos[self.finger_q[side]]) - G1_HAND_KD * d.qvel[self.finger_v[side]]
            d.ctrl[self.finger_a[side]] = np.clip(tau, -dex5.EFFORT, dex5.EFFORT)

    def palm_contact(self, side: str, on: bool):
        """An open hand presses on the cloth; a closed one holds it through the pinch only. With the palm pressing
        while it held, a hand holding the duvet through the cover pinned the cover too, and a hand pulling the
        cover's opening pressed it into the duvet: the grip slid at its 40 N limit and the opening moved 2-7 cm
        of a 38 cm pull (measured; 9-21 cm with the palm off)."""
        for g in self.hand_geoms[side]:
            self.m.geom_contype[g] = 1 if on else 0
            self.m.geom_conaffinity[g] = 2 if on else 0

    def release_inner(self, side: str):
        pass

    def slip_inner(self):
        pass

    def obs(self) -> dict:
        """What a recorded row keeps of the scene: every cloth vertex (and a rigid inner object's pose)."""
        return {"duvet": self.cloth("duvet1").round(4).ravel().tolist(),
                "cover": self.cloth("cover1").round(4).ravel().tolist()}

    def seg_clear(self, a, b, margin: float = LOS_MARGIN) -> bool:
        """No cloth crosses the segment a -> b, except within `margin` of b."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        n = float(np.linalg.norm(b - a))
        if n <= margin:
            return True
        return self.clear_between(a, a + (b - a) * (1 - margin / n))

    def surface_above(self, x) -> float | None:
        """Height of the first cloth surface straight above the point x, or None."""
        best = None
        for c, T in self.tris.items():
            P = self.cloth(c)
            A, B, C = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
            v0, v1, v2 = (B - A)[:, :2], (C - A)[:, :2], x[:2] - A[:, :2]
            den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
            ok = np.abs(den) > 1e-9
            den = np.where(ok, den, 1.0)
            b1 = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den
            b2 = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
            z = A[:, 2] + b1 * (B - A)[:, 2] + b2 * (C - A)[:, 2]
            z = z[ok & (b1 >= 0) & (b2 >= 0) & (b1 + b2 <= 1) & (z > x[2])]
            if len(z) and (best is None or z.min() < best):
                best = float(z.min())
        return best

    def visible(self, p, cloth: str, ks) -> np.ndarray:
        """For cloth points ks: does the straight line from p reach each without crossing any cloth on the way
        (Moller-Trumbore against every triangle of both cloths but the point's own; the last LOS_MARGIN m spared)?"""
        ks = np.asarray(ks, int)
        if not len(ks):
            return np.zeros(0, bool)
        V = self.cloth(cloth)[ks]
        dirs = V - p
        length = np.linalg.norm(dirs, axis=1)
        ok = np.ones(len(ks), bool)
        for c, T in self.tris.items():
            P = self.cloth(c)
            A, B, C = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
            e1, e2 = B - A, C - A
            h = np.cross(dirs[:, None, :], e2[None])                     # (k, t, 3)
            det = np.einsum("tj,ktj->kt", e1, h)
            inv = np.where(np.abs(det) > 1e-12, 1.0 / np.where(det == 0, 1, det), 0.0)
            sv = p - A                                                   # (t, 3)
            u = np.einsum("tj,ktj->kt", sv, h) * inv
            qv = np.cross(sv, e1)                                        # (t, 3)
            v = np.einsum("kj,tj->kt", dirs, qv) * inv
            t = np.einsum("tj,tj->t", e2, qv)[None, :] * inv
            hit = (np.abs(det) > 1e-12) & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0) & \
                  (t < (1 - LOS_MARGIN / np.maximum(length, 1e-9))[:, None])
            if c == cloth:
                hit &= ~(T[None, :, :] == ks[:, None, None]).any(axis=2)   # its own triangles don't hide it
            ok &= ~hit.any(axis=1)
        return ok

    def clear_between(self, a, b) -> bool:
        """No cloth triangle crosses the segment a -> b."""
        dirs = (np.asarray(b) - np.asarray(a))[None]
        for c, T in self.tris.items():
            P = self.cloth(c)
            A, B, C = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
            e1, e2 = B - A, C - A
            h = np.cross(dirs[:, None, :], e2[None])
            det = np.einsum("tj,ktj->kt", e1, h)
            inv = np.where(np.abs(det) > 1e-12, 1.0 / np.where(det == 0, 1, det), 0.0)
            sv = np.asarray(a) - A
            u = np.einsum("tj,ktj->kt", sv, h) * inv
            qv = np.cross(sv, e1)
            v = np.einsum("kj,tj->kt", dirs, qv) * inv
            t = np.einsum("tj,tj->t", e2, qv)[None, :] * inv
            if ((np.abs(det) > 1e-12) & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0) & (t < 1)).any():
                return False
        return True

    def hem_points(self, p, vc: list, near: list, mode: str) -> list:
        """The opening's points a hem grip takes. mode 'top': the top layer's only (a person pinching the top edge;
        the bottom layer stays on the bed). 'auto' (and 'duvet'): every layer the fingers reach, as the cover_on wins
        were played (a top-only rule for a hand coming down from above was tried and left out: the bot's cover_on
        relies on both-layer grips). [] when no opening point is in reach."""
        top = [k for k in vc if k in self.hem_top]
        if mode == "top":
            return top[:GRIP_PTS["hem"]] if any(k in self.hem_top for k in near) else []
        if not any(k in self.hem for k in near):
            return []
        return [k for k in vc if k in self.hem][:GRIP_PTS["hem"]]

    def _pin(self, side: str, picks: list) -> int:
        """Attach these (cloth, vertex) points to the hand where they are (manip.Pinch's anchors, a fist's limit)."""
        d, pin = self.d, self.pinch
        pin.open(d, side)
        w = pin.wrist[side]
        R = d.xmat[w].reshape(3, 3)
        gp = d.site_xpos[pin.site[side]]
        got = []
        for c, k in picks:
            bodies, eqs = pin.verts[c]
            e = eqs[side][k]
            self.m.eq_data[e, 0:3] = R.T @ (gp - d.xpos[w])
            self.m.eq_data[e, 3:6] = gp - d.xpos[bodies[k]]
            d.eq_active[e] = 1
            got.append(e)
        pin.held[side] = got
        pin.hand_limit[side] = manip.FIST_N if got else None
        return len(got)

    def grab(self, side: str, mode: str = "auto") -> str:
        """Close the hand on the cloth it can reach (line of sight from the palm, `visible`; reach from the grasp point).
        Returns the kind of grip ('' for nothing):
          hem    the cover's opening: the opening's points in reach (0.22 m, up to 6), on whichever layers the fingers
                 reach (the bottom layer only where no duvet is in the way); an edge can be taken alone
          cover  cover points in reach (0.14 m, up to 4) with no duvet under them
          stack  cover points over the duvet, taken from outside: the duvet points right under them come along
                 (a fist closing on a covered spot holds the cover and the duvet together)
          duvet  duvet points the fingers reach directly (0.25 m, up to 4): where the duvet is bare (past the cover's
                 opening, outside it) or from inside the cover, reached in through the opening
        mode 'duvet' (Shift): the duvet if any of it is in reach, else the stack; 'auto': whatever is nearest."""
        p = self.d.site_xpos[self.pinch.site[side]].copy()
        eye = self.d.geom_xpos[self.palm[side]].copy()        # the line of sight starts at the palm (see GRIP_RULE)
        # ... and at the fingertips too, when nothing lies between the palm and them (they have not been pushed
        # through a layer): fingers reach round an edge the palm can't see, e.g. the opening's hem right under them
        eyes = [eye] + ([p] if self.clear_between(eye, p) else [])
        C, D = self.cloth("cover1"), self.cloth("duvet1")
        dc, dd = np.linalg.norm(C - p, axis=1), np.linalg.norm(D - p, axis=1)
        cc = [int(k) for k in np.argsort(dc) if dc[k] <= GRIP_R["hem"]]
        cd = [int(k) for k in np.argsort(dd) if dd[k] <= GRIP_R["duvet"]]
        vis_c = np.any([self.visible(e, "cover1", cc) for e in eyes], axis=0) if cc else []
        # an edge can be pinched with the fingers curled round it: the opening's points count from the fingertips
        # even when the palm rests on the cover (its top layer then lies between palm and fingertips)
        if cc and len(eyes) == 1:
            hem = np.array([k in self.hem for k in cc])
            vis_c = vis_c | (hem & self.visible(p, "cover1", cc))
        vis_d = np.any([self.visible(e, "duvet1", cd) for e in eyes], axis=0) if cd else []
        vc = [k for k, ok in zip(cc, vis_c) if ok]
        vd = [k for k, ok in zip(cd, vis_d) if ok]
        cover_near = [k for k in vc if dc[k] <= GRIP_R["cover"]]
        if mode == "top":
            hem = self.hem_points(p, vc, cover_near, "top")
            return "hem" if hem and self._pin(side, [("cover1", k) for k in hem]) else ""
        duvet_first = bool(vd) and (mode == "duvet" or not vc or dd[vd[0]] < dc[vc[0]])
        if duvet_first:
            return "duvet" if self._pin(side, [("duvet1", k) for k in vd[:GRIP_PTS["duvet"]]]) else ""
        # an edge can be taken alone: the opening, if the fingers reach any of it, comes without the duvet
        if mode != "duvet" and any(k in self.hem for k in cover_near):
            hem = self.hem_points(p, vc, cover_near, mode)
            return "hem" if self._pin(side, [("cover1", k) for k in hem]) else ""
        pts = cover_near[:GRIP_PTS["cover"]]
        if not pts:
            return ""
        # the duvet right under the gripped cover points (within half a cover grid sideways, below them)
        under = []
        for k in np.argsort(np.min(np.linalg.norm(D[:, None, :2] - C[pts][None, :, :2], axis=2), axis=1)):
            j = int(np.argmin(np.linalg.norm(D[k, :2] - C[pts, :2], axis=1)))
            if np.linalg.norm(D[k, :2] - C[pts[j], :2]) < 0.12 and D[k, 2] < C[pts[j], 2] and len(under) < GRIP_PTS["duvet"]:
                under.append(int(k))
        picks = [("cover1", k) for k in pts] + [("duvet1", k) for k in under]
        return ("stack" if under else "cover") if self._pin(side, picks) else ""

    # ---- measures -------------------------------------------------------------------------------------------------
    def cloth(self, c: str) -> np.ndarray:
        f = self._flex[c]
        a = self.m.flex_vertadr[f]
        return self.d.flexvert_xpos[a:a + self.m.flex_vertnum[f]].copy()

    def score(self) -> dict:
        """inside: the cover's share of the duvet's length (linen.inside = bags.covered, the measure behind
        judge.py's duvet*_inside bars); on_bed: the share of the duvet's points on the mattress (strip_bed.on_bed)."""
        D = self.cloth("duvet1")
        inside = L.inside(self.m, self.d, "cover1", self.spec.cover_count, D.mean(axis=0), 0.0,
                          self.spec.duvet_size[1] / 2)
        cx, cy = self.lay.bed_center
        bw, bl = self.lay.bed_size
        on = (np.abs(D[:, 0] - cx) < bw / 2 + 0.05) & (np.abs(D[:, 1] - cy) < bl / 2 + 0.05) & \
             (D[:, 2] > self.lay.mattress_top - 0.02)
        on_bed = round(float(on.mean()), 3)
        ok = (inside >= SUCCESS["cover_on"]) if self.task == "cover_on" else (inside <= SUCCESS["cover_off"])
        return {"inside": inside, "on_bed": on_bed, "success": bool(ok and on_bed >= ON_BED)}

    def start_text(self) -> str:
        return {"cover_on": "linen's started cover: its closed end over the duvet's head end, about 40 % on",
                "cover_off": "the cover fully on the duvet, settled 10 s"}.get(self.task, self.task)

    def success_rule(self) -> dict:
        return {"inside": (">= " if putting_on(self.task) else "<= ") + str(SUCCESS[self.task]),
                "on_bed": f">= {ON_BED}"}

    def cloth_settings(self) -> dict:
        """The cloth this episode ran on, as compiled (recorded in every episode's meta.json)."""
        fc, fd = self._flex["cover1"], self._flex["duvet1"]
        sol = {self.m.eq_obj1id[e]: self.m.eq_solref[e].tolist() for e in range(self.m.neq)
               if self.m.eq_type[e] == mujoco.mjtEq.mjEQ_FLEX}
        return {"linen_version": L.VERSION, "edges": self.edges, "iterations": int(self.m.opt.iterations),
                "support_friction": self.spec.support_friction,
                "edge_solref": {"cover": sol.get(fc), "duvet": sol.get(fd)},
                "friction": {"cover": self.m.flex_friction[fc].round(4).tolist(),
                             "duvet": self.m.flex_friction[fd].round(4).tolist()},
                "cover_count": list(self.spec.cover_count), "cover_size": list(self.spec.cover_size),
                "cover_gap": self.spec.cover_gap, "cover_mass": self.spec.cover_mass,
                "cover_radius": self.spec.cover_radius, "duvet_count": list(self.spec.duvet_count),
                "duvet_size": list(self.spec.duvet_size), "duvet_mass": self.spec.duvet_mass,
                "duvet_radius": self.spec.duvet_radius, "duvet_solref": list(self.spec.duvet_solref),
                "duvet_solimp": list(self.spec.duvet_solimp) if self.spec.duvet_solimp else None,
                "duvet_bend": self.spec.duvet_bend, "duvet_bend_t": self.spec.duvet_bend_t,
                "cover_verts": int(self.m.flex_vertnum[fc]), "duvet_verts": int(self.m.flex_vertnum[fd])}

    def wrists(self) -> dict:
        return {s: {"pos": self.d.mocap_pos[self.mocap[s]].round(5).tolist(),
                    "quat": self.d.mocap_quat[self.mocap[s]].round(6).tolist()} for s in HANDS}

    def held_points(self, side: str) -> list:
        """(cloth, vertex) for each point the hand holds now (the slip rule can let some go)."""
        if not hasattr(self, "_eq_pt"):
            self._eq_pt = {int(e): (c, k) for c, (_, eqs) in self.pinch.verts.items()
                           for sd in HANDS for k, e in enumerate(eqs[sd])}
        return [self._eq_pt[int(e)] for e in self.pinch.held[side]]

    def clamp_reach(self, side: str, p: np.ndarray) -> np.ndarray:
        """The wrist target held to the robot's reach (no limit here: the duvet tasks have free hands)."""
        return p

    def reach(self, side: str) -> dict | None:
        """How far the wrist is out: dist / arm (1.0 = at full stretch) and the bend it needs (None: no robot)."""
        return None

    def hand_state(self) -> dict:
        """Per hand: what it holds (the grip kind, '' for nothing), how many cover / duvet points, the grip command,
        the grasp point's height above the mattress top (m), and how far it is out of the robot's reach."""
        out = {}
        for s in HANDS:
            pts = self.held_points(s)
            inner = sum(c == self.inner for c, _ in pts) + int(self.welded.get(s, False))
            out[s] = {"holding": self.grip_kind[s] if (pts or self.welded.get(s)) else "",
                      "cover_points": sum(c != self.inner for c, _ in pts), "duvet_points": inner,
                      "grip": int(self.grip[s]),
                      "height": round(float(self.d.site_xpos[self.pinch.site[s]][2] - self.lay.mattress_top), 3),
                      **({"reach": r} if (r := self.reach(s)) else {}), **self.forces(s)}
        return out

    def forces(self, side: str) -> dict:
        """grip_force: what the held cloth pulls on the hand (N, the norm of the summed force of its pinch
        constraints, as manip.Pinch.slip measures it); grip_limit: where that grip starts to slide (a fist's total,
        manip.FIST_N, or SLIP_N per point; None when nothing is held); press_force: the summed normal force of the
        hand's palm and finger contacts with anything (N)."""
        m, d = self.m, self.d
        held = self.pinch.held[side]
        grip = 0.0
        if held:
            rows = np.isin(d.efc_id[:d.nefc], held) & (d.efc_type[:d.nefc] == mujoco.mjtConstraint.mjCNSTR_EQUALITY)
            if rows.any():
                grip = float(np.linalg.norm(d.efc_force[:d.nefc][rows].reshape(-1, 3).sum(axis=0)))
        lim = self.pinch.hand_limit.get(side) if held else None
        if held and lim is None:
            lim = manip.SLIP_N
        press = 0.0
        if d.ncon:
            g = d.contact.geom[:d.ncon]
            mine = np.isin(g, self.hand_geoms[side]).any(axis=1)
            F = np.zeros(6)
            for i in np.nonzero(mine)[0]:
                mujoco.mj_contactForce(m, d, int(i), F)
                press += float(F[0])
        return {"grip_force": round(grip, 1), "press_force": round(press, 1),
                "grip_limit": None if lim is None else round(float(lim), 1)}

    def mouth(self, bag: str | None = None) -> float:
        """The opening's height: median z of its top layer minus its bottom layer's (m)."""
        C = self.cloth(bag or self.bag)
        return float(np.median(C[self.hem_top, 2]) - np.median(C[self.hem_bot, 2]))

    def update_steps(self, score: dict) -> dict:
        """Tick the task's checklist from the sim state; returns {"steps": [{id, label, done}], "step": current}."""
        kinds = [self.grip_kind[s] for s in HANDS if self.pinch.held[s]]
        d = self.done
        d.setdefault("hold_duvet", False)
        if "duvet" in kinds:
            d["hold_duvet"] = True
        if self.task == "cover_on":
            if "hem" in kinds:
                d["take_opening"] = True
                if self.mouth() >= self.mouth0 + MOUTH_OPEN:
                    d["open_mouth"] = True
            if score["inside"] >= self.start_score["inside"] + GAIN:
                d["pull_along"] = True
            d["covered"] = bool(score["success"])
        else:
            for s in HANDS:
                if any(c == self.bag and self.cover_row[k] >= self.cover_rows - CLOSED_ROWS
                       for c, k in self.held_points(s)):
                    d["take_closed_end"] = True
            if score["inside"] <= self.start_score["inside"] - LOSS:
                d["pull_off"] = True
            d["uncovered"] = bool(score["success"])
        steps = [{"id": k, "label": lab, "done": bool(d.get(k, False))} for k, lab in STEPS[self.task]]
        cur = next((i for i, st in enumerate(steps) if not st["done"]), len(steps) - 1)
        return {"steps": steps, "step": cur}

    def held(self) -> dict:
        return {s: len(self.pinch.held[s]) + int(self.welded.get(s, False)) for s in HANDS}

    @property
    def t(self) -> float:
        return self.k / HZ


# What a start seed changes in the pillow tasks (seed 0: everything as prepared), so that no two runs see the same room:
# where the robot stands (its pelvis this much further from the bed or along it), where the pillow and its case lie
# (moved and turned together; a pillow 2 cm from the edge only moves in a little), where the spare case lies and how
# it is turned (on its own; spare_y: + further from the pillow), and the pillow's weight and the cases' friction. Each is uniform in its range.
WORLD = {"edge": (-0.04, 0.06), "stance_y": (-0.08, 0.08),
         "stack_x": (-0.01, 0.10), "stack_y": (-0.08, 0.08), "stack_deg": (-8.0, 8.0),
         "spare_x": (0.0, 0.08), "spare_y": (-0.02, 0.08), "spare_deg": (-12.0, 12.0),
         "pillow_mass": (0.8, 1.25), "case_friction": (0.8, 1.2)}
WORLD0 = {k: (1.0 if k in ("pillow_mass", "case_friction") else 0.0) for k in WORLD}


def fresh_seed() -> int:
    """A new start seed for a run that names none (1..999999: never 0, the prepared start)."""
    return int(np.random.default_rng().integers(1, 1_000_000))


def draw_world(seed: int) -> dict:
    """The randomised world for a start seed (WORLD0 for seed 0)."""
    if not seed:
        return dict(WORLD0)
    r = np.random.default_rng(seed)
    return {k: round(float(r.uniform(lo, hi)), 4) for k, (lo, hi) in WORLD.items()}


def _turn(P, c, deg: float, shift) -> np.ndarray:
    """Points P turned deg about the vertical through c, then moved by shift (x, y)."""
    a = np.radians(deg)
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    return (np.asarray(P, float) - c) @ R.T + c + [shift[0], shift[1], 0]


class CaseScene(Scene):
    """The pillow tasks: one pillow (rigid, 0.6 kg) and its case (linen.S's case, a bag on bags.bag_points) on the
    mattress, the same frame, headboard and wall, and the same hands. The pillow is held by welding it to the hand
    (manip.grip_tool), only where the fingers can reach it: where it is bare, or from inside the case's opening.

    case_off: the pillow in its case, fully on (as the side model builds it), settled 3 s.
    case_on:  the bare pillow, its case lying flat CASE_GAP beyond the pillow's head-ward end, the opening toward it
              (pillow_scenes' pillow_on layout, the pillow then the case along the bed).
    Score: bags.enclosed, the share of the pillow's length the case encloses (in the pillow's own frame)."""

    kind = "case"
    bag, inner = "case1", "pillow1"
    cloths = ("case1",)
    TASKS = ("case_off", "case_on", "case_on_started")
    ITERATIONS = None         # the side model's 30 (the pillow scene runs faster than real time)

    def _model_spec(self):
        self.spec = CASE_SPEC
        cx, cy = self.lay.bed_center
        bw, bl = self.lay.bed_size
        sup = {"half": [bw / 2, bl / 2, (self.lay.mattress_top + L.SHEET_T) / 2], "center": [cx, cy],
               "wall_y": self.lay.room[1], "places": [self.place()]}
        return L._side_model("case", self.spec, sup)

    def _extra_spec(self, s):
        self._robot_marker(s)
        for side in HANDS:
            manip.add_tool_weld(s, "pillow1", side)
            # the same hold as a pivot (position only), for when both hands hold the pillow
            s.add_equality(name=f"ball_{side}_pillow1", type=mujoco.mjtEq.mjEQ_CONNECT, name1=f"{side}_wrist_yaw_link",
                           name2="pillow1", objtype=mujoco.mjtObj.mjOBJ_BODY, active=False, solref=[0.02, 1.0],
                           data=np.zeros(12))

    def _bag_dims(self):
        return self.spec.case_size, self.spec.case_count, self.spec.case_gap

    def _park_reach(self):
        """The hands 0.25 m in front of the upright robot, 0.18 m below its shoulders, palms down."""
        st = self.stance()
        for side, sg in (("left", 1), ("right", -1)):
            self.d.mocap_pos[self.mocap[side]] = st + [0.22, sg * 0.18, ROBOT["torso"] - 0.18]
        self.pose_robot()

    def _robot_marker(self, s):
        """The robot drawn where it stands, without collisions: a torso capsule, the shoulders, and its reach at the
        pillow's height (a thin disc per arm)."""
        self.stance_dy, self.stance_dx, self.lean = 0.0, 0.0, 0.0
        st = self.stance()
        # collides with the cloth (contype 2, conaffinity 3) and the pillow (1, 1); not with the bed or the hands (all
        # static or mocap: MuJoCo skips those pairs)
        g = dict(contype=1, conaffinity=0)
        grey = [0.55, 0.57, 0.62, 1.0]
        body = s.worldbody.add_body(name="robot", mocap=True, pos=list(st))     # the torso: tilts with the lean
        body.add_geom(name="robot_torso", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[ROBOT["r_torso"], 0, 0],
                      fromto=[0, 0, 0, 0, 0, ROBOT["torso"] - 0.04], rgba=[0.55, 0.57, 0.62, 0.35], group=1, **g)
        body.add_geom(name="robot_legs", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[0.08, 0, 0],
                      fromto=[0, 0, -0.75, 0, 0, -0.05], rgba=[0.55, 0.57, 0.62, 0.35], group=1, contype=0, conaffinity=0)
        g1 = ARM_MODEL == "g1"
        for side in HANDS:
            for seg, length, r in (("upper", ROBOT["upper"], ROBOT["r_upper"]), ("fore", ROBOT["fore"], ROBOT["r_fore"])):
                b = s.worldbody.add_body(name=f"robot_{side}_{seg}", mocap=True, pos=list(st))
                # with the G1's arms (g1arms) the capsules stay only as the arm the limits compute with
                b.add_geom(name=f"robot_{side}_{seg}", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[r, 0, 0],
                           fromto=[0, 0, 0, 0, 0, length], rgba=[0, 0, 0, 0] if g1 else grey,
                           **(dict(contype=0, conaffinity=0) if g1 else g))
        if g1:
            # the G1's own torso and arm meshes, posed each tick by inverse kinematics on its joints (the user: the
            # flat hands and capsule arms passed for a robot; use the robot's real arms and hands)
            import g1arms
            g1arms.add_bodies(s)

    def place(self) -> list:
        """The pillow: 2 cm in from the bed's long side (-x), where the robot stands, its length along the bed."""
        cx, cy = self.lay.bed_center
        bw, _ = self.lay.bed_size
        return [round(cx - bw / 2 + 0.02 + self.spec.pillow_half[0], 4), round(cy - 0.45, 4),
                round(self.lay.mattress_top + L.SHEET_T + 0.075, 4)]

    # ---- the robot's reach (ROBOT) ------------------------------------------------------------------------------
    def stance(self) -> np.ndarray:
        """The robot's pelvis (x, y, z): at the bed's -x side, facing +x, level with the middle of the pillow tasks'
        reach (between the pillow and a case laid past its end), plus its side-step along the bed (stance_dy) and its
        step toward the bed (stance_dx)."""
        return self.stance0() + [getattr(self, "stance_dx", 0.0), getattr(self, "stance_dy", 0.0), 0]

    def stance0(self) -> np.ndarray:
        cx, cy = self.lay.bed_center
        bw, _ = self.lay.bed_size
        w = getattr(self, "world", WORLD0)
        return np.array([cx - bw / 2 - ROBOT["pelvis_from_edge"] - w["edge"], self.place()[1] + 0.07 + w["stance_y"],
                         ROBOT["pelvis_z"]])

    def dx_range(self) -> tuple[float, float]:
        """How far the robot may step toward the bed (+) or back (-) from where it started: its pelvis between
        pelvis_min and pelvis_max from the bed's edge."""
        cx, _ = self.lay.bed_center
        gap = (cx - self.lay.bed_size[0] / 2) - self.stance0()[0]          # pelvis to the bed's edge now
        return gap - ROBOT["pelvis_max"], gap - ROBOT["pelvis_min"]

    def tick(self, action: dict) -> dict:
        """As Scene.tick, and action["robot"] = {"dy": along the bed, "dx": toward it}: where the robot steps to, from
        where it started (limited, at a walking pace)."""
        r = action.get("robot") if isinstance(action.get("robot"), dict) else None
        if r is not None:
            v = ROBOT["step_speed"] / HZ
            for key, attr, (lo, hi) in (("dy", "stance_dy", (-ROBOT["step_max"], ROBOT["step_max"])),
                                        ("dx", "stance_dx", self.dx_range())):
                now = getattr(self, attr)
                try:
                    goal = float(np.clip(float(r.get(key, now if key == "dx" else 0.0)), lo, hi))
                except (TypeError, ValueError):
                    goal = now
                if np.isfinite(goal):
                    setattr(self, attr, now + float(np.clip(goal - now, -v, v)))
        out = super().tick(action)
        self.pose_robot()
        return out

    # ---- the robot's body: torso and arms, posed from where the wrists are ----------------------------------------
    def _elbow(self, side: str, S: np.ndarray, W: np.ndarray) -> tuple[np.ndarray, bool]:
        """The elbow for shoulder S and wrist W (two links; the wrist taken nearer if out of reach), the one nearest
        to outward and down whose height keeps the arm off the mattress over the bed. ok False: none does."""
        L1, L2 = ROBOT["upper"], ROBOT["fore"]
        D = W - S
        d = float(np.clip(np.linalg.norm(D), abs(L1 - L2) + 1e-3, L1 + L2 - 1e-4))
        n = D / (np.linalg.norm(D) or 1.0)
        a = (L1 * L1 - L2 * L2 + d * d) / (2 * d)
        r = float(np.sqrt(max(L1 * L1 - a * a, 0.0)))
        C = S + a * n
        pref = np.array([0.0, 0.6 * (1 if side == "left" else -1), -1.0])
        u = pref - np.dot(pref, n) * n
        u = u / (np.linalg.norm(u) or 1.0)
        v = np.cross(n, u)
        cx, cy = self.lay.bed_center
        bw, bl = self.lay.bed_size
        zmin = self.lay.mattress_top + ROBOT["elbow_clear"]
        best = None
        for phi in sorted(np.linspace(-np.pi, np.pi, 25), key=abs):
            E = C + r * (np.cos(phi) * u + np.sin(phi) * v)
            over = abs(E[0] - cx) < bw / 2 and abs(E[1] - cy) < bl / 2
            if not over or E[2] >= zmin:
                return E, True
            if best is None or E[2] > best[2]:
                best = E
        return best, False

    def _lean_needed(self, side: str, p) -> float:
        """The least bend (deg) that brings the hand within 95 % of the arm's length (the nearest shoulder position
        if none does): upright when the hands are close, bent only as far as the reach asks."""
        S_ = self.shoulders(side)
        dist = np.linalg.norm(S_ - np.asarray(p, float), axis=1)
        ok = np.nonzero(dist <= 0.95 * ROBOT["arm"])[0]
        i = int(ok[0]) if len(ok) else int(np.argmin(dist))
        return float(np.linspace(0, ROBOT["lean_max_deg"], len(S_))[i])

    def pose_robot(self):
        """The torso and both arms where the wrists are: the lean the further hand needs (both share it), then each
        elbow (_elbow). Mocap bodies, so the physics' cloth and pillow collide with them."""
        if not hasattr(self, "lean"):
            return
        W = {s: self.d.mocap_pos[self.mocap[s]].copy() for s in HANDS}
        self.lean = max(self._lean_needed(s, W[s]) for s in HANDS)
        th = np.radians(self.lean)
        st = self.stance()
        up = np.array([np.sin(th), 0.0, np.cos(th)])
        q = np.zeros(4)
        mujoco.mju_quatZ2Vec(q, up)
        i = self.m.body("robot").mocapid[0]
        self.d.mocap_pos[i], self.d.mocap_quat[i] = st, q
        elbows = {}
        for s in HANDS:
            S = st + [0, (1 if s == "left" else -1) * ROBOT["shoulder_dy"], 0] + ROBOT["torso"] * up
            E, _ = self._elbow(s, S, W[s])
            for seg, a, b in (("upper", S, E), ("fore", E, W[s])):
                j = self.m.body(f"robot_{s}_{seg}").mocapid[0]
                qq = np.zeros(4)
                mujoco.mju_quatZ2Vec(qq, (b - a) / (np.linalg.norm(b - a) or 1.0))
                self.d.mocap_pos[j], self.d.mocap_quat[j] = a, qq
            elbows[s] = E
        if ARM_MODEL == "g1":
            if not hasattr(self, "g1"):
                import g1arms
                self.g1 = g1arms.G1Arms()
                self.g1_mocap = {n: self.m.body(f"g1_{n}").mocapid[0] for n in g1arms.links()}
            wr = {s: (W[s], self.d.mocap_quat[self.mocap[s]].copy()) for s in HANDS}
            self.g1.solve(st, self.lean, wr, elbows)
            for n, (pos, quat) in self.g1.poses().items():
                self.d.mocap_pos[self.g1_mocap[n]], self.d.mocap_quat[self.g1_mocap[n]] = pos, quat

    def _arm(self, side: str, W: np.ndarray, lean: float | None = None,
             quat=None) -> list[tuple[np.ndarray, np.ndarray, float]]:
        """The arm's two links for wrist W at this lean (default: the current one), and with the hand's orientation
        the hand too (palm and fingers as one capsule, wrist to fingertips): [(start, end, radius)]."""
        th = np.radians(getattr(self, "lean", 0.0) if lean is None else lean)
        S = self.stance() + [0, (1 if side == "left" else -1) * ROBOT["shoulder_dy"], 0] + \
            ROBOT["torso"] * np.array([np.sin(th), 0.0, np.cos(th)])
        E, _ = self._elbow(side, S, W)
        links = [(S, E, ROBOT["r_upper"]), (E, W, ROBOT["r_fore"])]
        if quat is not None:
            # the hand (palm and fingers, 0.19 long, 0.084 wide, 0.024 thick) as two thin capsules along its long
            # edges: one capsule wide enough for its width was 4 cm too thick and held hands working close together
            # apart (the put-on's strokes gained 0-3 cm each, 0/12 random rooms)
            R = _quat_mat(np.asarray(quat, float))
            sg = -1.0 if side == "left" else 1.0
            for e in (-1.0, 1.0):
                a = W + R @ np.array([PALM_POS[0] - PALM_HALF[0], sg * PALM_POS[1], e * (PALM_HALF[2] - HAND_R)])
                b = W + R @ np.array([FINGERS_POS[0] + FINGERS_HALF[0], sg * FINGERS_POS[1],
                                      e * (PALM_HALF[2] - HAND_R)])
                links.append((a, b, HAND_R))
        return links

    def limit(self, side: str, pos, quat) -> tuple[np.ndarray, np.ndarray]:
        """As Scene.limit, and the robot's own body: the height limit (a wrist whose arm would go through the mattress,
        no elbow keeping clear of it, is held higher, a centimetre at a time, up to 15 cm) and self-collision (the
        wrists kept hand_gap apart; an arm that would touch the other is moved out to its own side, 1 cm at a time)."""
        p, q = super().limit(side, pos, quat)
        if not hasattr(self, "lean"):
            return p, q
        other = "right" if side == "left" else "left"
        po = self.d.mocap_pos[self.mocap[other]].copy()
        d = p - po
        n = float(np.linalg.norm(d))
        if n < ROBOT["hand_gap"]:
            u = d / n if n > 1e-6 else np.array([0.0, 1.0 if side == "left" else -1.0, 0.0])
            p = po + u * ROBOT["hand_gap"]
        out = np.array([0.0, 1.0 if side == "left" else -1.0, 0.0])     # this arm's own side

        qo = self.d.mocap_quat[self.mocap[other]].copy()

        def arms_gap(w):
            # both arms and hands at the lean pose_robot will give them with this wrist (the further hand sets it for
            # both: checked at the old lean, the shoulders then moved and the elbows crossed, 3.5 cm deep in random
            # rooms). The hands count too: arms alone, a forearm lay through the other hand in 694 of 1853 frames
            lean = max(self._lean_needed(side, w), self._lean_needed(other, po))
            return min(_seg_dist(a0, a1, b0, b1) - (ra + rb) for a0, a1, ra in self._arm(side, w, lean, q)
                       for b0, b1, rb in self._arm(other, po, lean, qo))
        for _ in range(20):
            if arms_gap(p) >= 0:
                break
            p = p + 0.01 * out
        for _ in range(15):
            S, _, _ = self._nearest_shoulder(side, p)
            _, ok = self._elbow(side, S, p)
            if ok:
                break
            p = p + [0, 0, 0.01]
        p = self.clamp_reach(side, p)
        # the reach clamp can pull the hand back in, through the other arm: then this hand stays where it is (as an arm
        # stopped by the other one), if it is clear there (kept when already crossed, it never got out: the right
        # hand stuck 50 cm from its target, 3.5 cm through the left arm, after a side-step)
        now = self.d.mocap_pos[self.mocap[side]].copy()
        if arms_gap(p) < 0 and arms_gap(now) >= 0:
            p = now
        if ARM_MODEL == "g1" and HAND_MODEL == "dex5":
            p = self._real_body_clear(side, p, q, now)
        if ARM_MODEL == "g1":
            p, q = self._arm_reaches(side, p, q)
        return p, q

    def _arm_reaches(self, side: str, p, q) -> tuple[np.ndarray, np.ndarray]:
        """The hand goes where the G1's arm can put it: the joints solved for the wanted wrist pose (within their
        limits, the elbow never bent backwards), then the hand placed at the solved wrist. Fitted after the hand, the
        arm contorted (an elbow at -46 deg, wrist joints at their limits) and the hand floated up to 3.4 cm off it
        (the user: what happened to the left arm and shoulder?)."""
        d = self.d
        i = self.mocap[side]
        save_p, save_q = d.mocap_pos[i].copy(), d.mocap_quat[i].copy()
        try:
            d.mocap_pos[i], d.mocap_quat[i] = p, q
            self.pose_robot()
            return self.g1.wrist_pose(side)
        finally:
            d.mocap_pos[i], d.mocap_quat[i] = save_p, save_q
            self.pose_robot()

    def _body_sets(self):
        """The robot's collision hulls per side (G1 arm links and Dex5 hand), and their bounding radii."""
        if not hasattr(self, "_bsets"):
            m = self.m
            name = lambda g: m.body(m.geom_bodyid[g]).name
            self._bsets = {s: np.array([g for g in range(m.ngeom) if m.geom_group[g] == 3
                                        and name(g).startswith((f"{s}_hand", f"g1_{s}"))]) for s in HANDS}
        return self._bsets

    def real_gap(self) -> float:
        """The real left/right gap now (m; negative: into each other): MuJoCo's distance between the two sides' hulls,
        for the pairs whose bounding spheres are within 5 cm."""
        m, d = self.m, self.d
        L, R = self._body_sets()["left"], self._body_sets()["right"]
        P = d.geom_xpos
        rb = m.geom_rbound
        near = np.linalg.norm(P[L][:, None] - P[R][None], axis=2) < (rb[L][:, None] + rb[R][None] + 0.05)
        fr = np.zeros(6)
        best = 0.05
        for i, j in zip(*np.nonzero(near)):
            best = min(best, mujoco.mj_geomDistance(m, d, int(L[i]), int(R[j]), 0.05, fr))
        return float(best)

    def _real_body_clear(self, side: str, p, q, now) -> np.ndarray:
        """The self-collision check on the real body: pose the G1 arms (and Dex5 hands) for this wrist and measure the
        real gap; into each other, the hand moves out to its own side a centimetre at a time (up to 15), else stays
        where it is if it is clear there. The capsule arm missed the G1's shoulders and the real hands' shapes: the
        left wrist and elbow went 5.5 cm into the right shoulder in 44 % of a lift's frames (room 5002)."""
        d = self.d
        i = self.mocap[side]
        save_p, save_q = d.mocap_pos[i].copy(), d.mocap_quat[i].copy()
        out = np.array([0.0, 1.0 if side == "left" else -1.0, 0.0])

        def gap_at(w):
            d.mocap_pos[i], d.mocap_quat[i] = w, q
            self.pose_robot()
            mujoco.mj_kinematics(self.m, d)
            return self.real_gap()
        try:
            p = np.asarray(p, float)
            g0 = gap_at(p)
            if g0 >= 0:
                return p
            # out to its own side, up, or both, a few cm at a time; else where it is; the first that is clear, else the
            # one that overlaps least (never deeper than going on: an arm reaching across the body, its elbow in the
            # other shoulder, did not clear by moving the hand sideways alone)
            tries = [p + k * 0.01 * out for k in (3, 6, 10, 15)] + [p + [0, 0, 0.01 * k] for k in (3, 6, 10)] + \
                    [p + k * 0.01 * out + [0, 0, 0.01 * k] for k in (5, 10)] + [now]
            best, best_g = p, g0
            for c in tries:
                c = self.clamp_reach(side, c)
                g = gap_at(c)
                if g >= 0:
                    return c
                if g > best_g:
                    best, best_g = c, g
            return best
        finally:
            d.mocap_pos[i], d.mocap_quat[i] = save_p, save_q
            self.pose_robot()

    def shoulders(self, side: str) -> np.ndarray:
        """Where the shoulder can be: (n, 3), upright to LEAN_MAX bent toward the bed (+x)."""
        h = self.stance() + [0, (1 if side == "left" else -1) * ROBOT["shoulder_dy"], 0]
        th = np.radians(np.linspace(0, ROBOT["lean_max_deg"], 16))
        return h + ROBOT["torso"] * np.stack([np.sin(th), np.zeros_like(th), np.cos(th)], axis=1)

    def _nearest_shoulder(self, side: str, p) -> tuple[np.ndarray, float, float]:
        S_ = self.shoulders(side)
        dist = np.linalg.norm(S_ - np.asarray(p, float), axis=1)
        i = int(np.argmin(dist))
        return S_[i], float(dist[i]), float(np.linspace(0, ROBOT["lean_max_deg"], 16)[i])

    def clamp_reach(self, side: str, p: np.ndarray) -> np.ndarray:
        s0, dist, _ = self._nearest_shoulder(side, p)
        return p if dist <= ROBOT["arm"] else s0 + (p - s0) * (ROBOT["arm"] / dist)

    def reach(self, side: str) -> dict:
        _, dist, lean = self._nearest_shoulder(side, self.d.mocap_pos[self.mocap[side]])
        return {"out": round(dist / ROBOT["arm"], 3), "lean_deg": round(lean, 1)}

    def _key(self, name: str) -> Path:
        key = hashlib.sha1(json.dumps([VERSION, L.VERSION, CASE_SPEC.__dict__, self.place(), self.edges, L.CASE_FRICTION,
                                       bags.EDGE_SOLREF, CASE_GAP, STARTED_DRAG], sort_keys=True,
                                      default=list).encode()).hexdigest()[:16]
        return CACHE / f"{name}-{key}.json"

    def _settled(self, secs: float) -> dict:
        for _ in range(int(secs / DT)):
            mujoco.mj_step(self.m, self.d)
        b = self.m.body("pillow1").id
        return {"case1": self.cloth("case1").round(5).tolist(),
                "pillow1": [self.d.xpos[b].round(5).tolist(), self.d.xquat[b].round(6).tolist()]}

    def _off_state(self) -> dict:
        path = self._key("case_off")
        if path.exists():
            return json.loads(path.read_text())
        mujoco.mj_resetData(self.m, self.d)
        self._constraints()
        self._park()
        out = self._settled(3.0)
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out))
        return out

    def _on_state(self) -> dict:
        path = self._key("case_on")
        if path.exists():
            return json.loads(path.read_text())
        mujoco.mj_resetData(self.m, self.d)
        self._constraints()
        self._park()
        px, py, pz = self.place()
        hy = self.spec.pillow_half[1]
        size, count, _ = self._bag_dims()
        P, _, _, _ = bags.bag_points(size, count, 0.012)          # the case flat, opening (-y) toward the pillow
        P = P + [px, py + hy + CASE_GAP + size[1] / 2, self.lay.mattress_top + L.SHEET_T + 0.02]
        L.apply(self.m, self.d, {"case1": P.tolist(), "pillow1": [[px, py, pz], [1, 0, 0, 0]]})
        out = self._settled(2.0)
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out))
        return out

    def start_state(self, task: str, seed: int) -> dict:
        st = {"case_off": self._off_state, "case_on": self._on_state, "case_on_started": self._started_state}[task]()
        return self._jitter(st, seed) if seed else st

    def spare(self) -> str | None:
        """The case lying flat beside the pillow (moved and turned on its own by the seed): case_on's, the swap's new."""
        return "case1" if self.task == "case_on" else None

    def _jitter(self, st: dict, seed: int) -> dict:
        """The start state in self.world (draw_world): the pillow and the case(s) moved and turned together about
        place(), then the spare case on its own about its centre."""
        w = self.world
        c = np.asarray(self.place(), float)
        a = np.radians(w["stack_deg"])
        out = {}
        for k, v in st.items():
            if k in self.cloths:
                P = _turn(v, c, w["stack_deg"], (w["stack_x"], w["stack_y"]))
                if k == self.spare():            # spare_y along the bed, away from the pillow
                    away = np.sign(P[:, 1].mean() - c[1] - w["stack_y"]) or 1.0
                    P = _turn(P, P.mean(axis=0), w["spare_deg"], (w["spare_x"], away * w["spare_y"]))
                out[k] = P.tolist()
            else:                       # a rigid body: [pos, quat]
                qz = np.zeros(4)
                mujoco.mju_mulQuat(qz, np.array([np.cos(a / 2), 0, 0, np.sin(a / 2)]), np.asarray(v[1], float))
                out[k] = [_turn([v[0]], c, w["stack_deg"], (w["stack_x"], w["stack_y"]))[0].tolist(), qz.tolist()]
        return out

    def reset(self, task: str | None = None, seed: int = 0):
        """As Scene.reset, in the world the seed draws (draw_world): the robot's stance, where the pillow and cases
        lie, the pillow's mass and the cases' friction (seed 0: as prepared)."""
        self.world = draw_world(seed)
        if not hasattr(self, "_nominal"):
            b = self.m.body("pillow1").id
            self._nominal = {"mass": float(self.m.body_mass[b]), "inertia": self.m.body_inertia[b].copy(),
                             "friction": {c: float(self.m.flex_friction[self._flex[c]][0]) for c in self.cloths}}
        b = self.m.body("pillow1").id
        self.m.body_mass[b] = self._nominal["mass"] * self.world["pillow_mass"]
        self.m.body_inertia[b] = self._nominal["inertia"] * self.world["pillow_mass"]
        for c, f in self._nominal["friction"].items():
            self.m.flex_friction[self._flex[c]][0] = f * self.world["case_friction"]
        super().reset(task, seed)

    def _started_state(self) -> dict:
        """case_on_started: the case started over the pillow's head-ward end, as linen's started cases for the robots
        (_prepare_side 'case': the case fully on, the pillow held, the whole case slid toward its closed end): from
        case_off's state, every case point pinned to one hand, drawn STARTED_DRAG m toward the head with the pillow
        held still, let go, settled 2 s. About a quarter of the pillow stays in."""
        path = self._key("case_on_started")
        if path.exists():
            return json.loads(path.read_text())
        st = self._off_state()
        mujoco.mj_resetData(self.m, self.d)
        self._constraints()
        self._park()
        L.apply(self.m, self.d, st)
        b = self.m.body("pillow1").id
        j = self.m.body_jntadr[b]
        qa, va = self.m.jnt_qposadr[j], self.m.jnt_dofadr[j]
        q0 = self.d.qpos[qa:qa + 7].copy()
        side = "left"
        i = self.mocap[side]
        self.d.mocap_pos[i] = self.cloth("case1").mean(axis=0) + [0, 0, 0.15]
        mujoco.mj_forward(self.m, self.d)
        n = len(self.cloth("case1"))
        self._pin(side, [("case1", k) for k in range(n)])
        self.pinch.hand_limit[side] = 1e6
        p0 = self.d.mocap_pos[i].copy()
        steps = int(2.0 / DT)
        for k in range(1, steps + 1):
            u = k / steps
            u = 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5
            self.d.mocap_pos[i] = p0 + [0, STARTED_DRAG * 2 * self.spec.pillow_half[1] * u, 0]
            mujoco.mj_step(self.m, self.d)
            self.d.qpos[qa:qa + 7], self.d.qvel[va:va + 6] = q0, 0
        self.pinch.open(self.d, side)
        self.pinch.hand_limit[side] = None
        self._park()
        out = self._settled(2.0)
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out))
        return out

    def start_text(self) -> str:
        return {"case_off": "the pillow in its case, fully on, settled 3 s",
                "case_on_started": f"the case started over the pillow's head-ward end (drawn back from fully on "
                                   f"by {STARTED_DRAG:.0%} of the pillow's length, about 40 % on)",
                "case_on": f"the bare pillow, its case lying flat {CASE_GAP} m beyond the pillow's head-ward end, "
                           "the opening toward it"}.get(self.task, self.task)

    # Holding the pillow: one hand holds it rigidly (a weld: position and orientation). With both hands on it, each
    # hand holds it at a point it can pivot about (a connect at the grasp point): two rigid holds disagreed as soon as
    # one hand moved round the other, fought (74 N) and slid, and the pillow could not be turned (the user, measured:
    # 0 of 45 degrees). Two points still hold its position and turn it; it may swing about the line between them.
    def _ball(self, side: str, on: bool):
        e = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_EQUALITY, f"ball_{side}_pillow1")
        if not on:
            self.d.eq_active[e] = 0
            self.ball[side] = False
            return
        w = self.pinch.wrist[side]
        b = self.m.body("pillow1").id
        gp = self.d.site_xpos[self.pinch.site[side]]
        self.m.eq_data[e, 0:3] = self.d.xmat[w].reshape(3, 3).T @ (gp - self.d.xpos[w])
        self.m.eq_data[e, 3:6] = self.d.xmat[b].reshape(3, 3).T @ (gp - self.d.xpos[b])
        self.d.eq_active[e] = 1
        manip.grip_tool(self.m, self.d, "pillow1", side, on=False)
        self.ball[side] = True

    def release_inner(self, side: str):
        if self.welded.get(side):
            manip.grip_tool(self.m, self.d, "pillow1", side, on=False)
            self._ball(side, False)
            self.welded[side] = False
            other = HANDS[1 - HANDS.index(side)]
            if self.welded.get(other) and self.ball.get(other):      # the other hand alone again: a rigid hold
                self._ball(other, False)
                manip.grip_tool(self.m, self.d, "pillow1", other, on=True)

    def weld_force(self, side: str) -> float:
        e = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_EQUALITY,
                              f"{'ball' if self.ball.get(side) else 'grip'}_{side}_pillow1")
        d = self.d
        rows = np.nonzero((d.efc_type[:d.nefc] == mujoco.mjtConstraint.mjCNSTR_EQUALITY) & (d.efc_id[:d.nefc] == e))[0]
        return float(np.linalg.norm(d.efc_force[rows[:3]])) if len(rows) >= 3 else 0.0

    def slip_inner(self):
        for side in HANDS:
            if self.welded.get(side) and self.weld_force(side) > PILLOW_SLIP_N:
                # slides: re-held where it is now
                if self.ball.get(side):
                    self._ball(side, True)
                else:
                    manip.grip_tool(self.m, self.d, "pillow1", side, on=True)

    def _weld(self, side: str) -> bool:
        other = HANDS[1 - HANDS.index(side)]
        if self.welded.get(other):            # both hands on the pillow: both hold it at pivots
            if not self.ball.get(other):
                self._ball(other, True)
            self._ball(side, True)
        else:
            manip.grip_tool(self.m, self.d, "pillow1", side, on=True)
        self.welded[side] = True
        return True

    def _pillow_point(self, p):
        """The point on the pillow's box nearest p, and its distance (0 inside)."""
        b = self.m.body("pillow1").id
        R = self.d.xmat[b].reshape(3, 3)
        c = self.d.xpos[b]
        loc = np.clip(R.T @ (np.asarray(p) - c), -np.asarray(self.spec.pillow_half), np.asarray(self.spec.pillow_half))
        q = c + R @ loc
        return q, float(np.linalg.norm(np.asarray(p) - q))

    def surface_below(self, x) -> float | None:
        """The cloth surfaces (Scene.surface_below) and the pillow's top face: a hand presses on a rigid pillow, it
        does not grind into it (683 N pressing on the bare pillow without this, measured)."""
        best = super().surface_below(x)
        b = self.m.body("pillow1").id
        R = self.d.xmat[b].reshape(3, 3)
        c = self.d.xpos[b]
        hx, hy, hz = self.spec.pillow_half
        loc = R.T @ (np.asarray(x) - c)
        if abs(loc[0]) <= hx and abs(loc[1]) <= hy and loc[2] > hz:
            top = float((c + R @ np.array([loc[0], loc[1], hz]))[2])
            if top < x[2] and (best is None or top > best):
                best = top
        return best

    def _over_pillow(self, pts) -> bool:
        b = self.m.body("pillow1").id
        R = self.d.xmat[b].reshape(3, 3)
        hx, hy, _ = self.spec.pillow_half
        loc = (self.cloth(self.bag)[pts] - self.d.xpos[b]) @ R
        return bool(((np.abs(loc[:, 0]) <= hx + 0.03) & (np.abs(loc[:, 1]) <= hy + 0.03) & (loc[:, 2] > 0)).any())

    def grab(self, side: str, mode: str = "auto") -> str:
        """As Scene.grab, with the pillow for the duvet:
          hem     the case's opening (its edge, alone)
          case    case points in reach, no pillow under them
          stack   case points over the pillow, from outside: the pillow comes along (welded), the case pinned
          pillow  the pillow, welded to the hand, where the fingers reach it: bare, or from inside the case
        mode 'duvet' (Shift): the pillow first."""
        self.release_inner(side)
        p = self.d.site_xpos[self.pinch.site[side]].copy()
        eye = self.d.geom_xpos[self.palm[side]].copy()
        eyes = [eye] + ([p] if self.clear_between(eye, p) else [])
        # the case the hand acts on: the nearest one (a swap has the old and the new case)
        self.bag = min(self.cloths, key=lambda c: float(np.linalg.norm(self.cloth(c) - p, axis=1).min()))
        bag = self.bag
        C = self.cloth(bag)
        dc = np.linalg.norm(C - p, axis=1)
        cc = [int(k) for k in np.argsort(dc) if dc[k] <= GRIP_R["hem"]]
        vis_c = np.any([self.visible(e, bag, cc) for e in eyes], axis=0) if cc else []
        if cc and len(eyes) == 1:
            hem = np.array([k in self.hem for k in cc])
            vis_c = vis_c | (hem & self.visible(p, bag, cc))
        vc = [k for k, ok in zip(cc, vis_c) if ok]
        near = [k for k in vc if dc[k] <= GRIP_R["cover"]]
        if mode == "top":
            hem = self.hem_points(p, vc, near, "top")
            self.pinch.open(self.d, side)
            return "hem" if hem and self._pin(side, [(bag, k) for k in hem]) else ""
        q, dp = self._pillow_point(p)
        pillow_ok = dp <= PILLOW_REACH and any(self.seg_clear(e, q) for e in eyes)
        if not pillow_ok:
            # the straight fingers' tips (open hand): reach, and a clear line from the palm to them and on to the pillow
            sg = -1.0 if side == "left" else 1.0
            w = self.pinch.wrist[side]
            ft = self.d.xpos[w] + self.d.xmat[w].reshape(3, 3) @ np.array(
                [FINGERS_POS[0] + FINGERS_HALF[0], sg * FINGERS_POS[1], 0.0])
            qt, dt = self._pillow_point(ft)
            if dt <= TIP_REACH and self.clear_between(eye, ft) and self.seg_clear(ft, qt):
                q, dp, pillow_ok = qt, min(dp, dt), True
        if pillow_ok and (mode == "duvet" or not vc or dp < dc[vc[0]]):
            self.pinch.open(self.d, side)
            return "pillow" if self._weld(side) else ""
        if mode != "duvet" and any(k in self.hem for k in near):
            hem = self.hem_points(p, vc, near, mode)
            return "hem" if self._pin(side, [(bag, k) for k in hem]) else ""
        pts = near[:GRIP_PTS["cover"]]
        if not pts:
            return ""
        self._pin(side, [(bag, k) for k in pts])
        if self._over_pillow(pts):
            self._weld(side)
            self.pinch.hand_limit[side] = STACK_SLIP_N
            return "stack"
        return "case"

    def forces(self, side: str) -> dict:
        out = super().forces(side)
        if self.welded.get(side):
            out["grip_force"] = round(out["grip_force"] + self.weld_force(side), 1)
            if out["grip_limit"] is None:
                out["grip_limit"] = PILLOW_SLIP_N
        return out

    def score(self) -> dict:
        b = self.m.body("pillow1").id
        inside = bags.enclosed(self.cloth("case1"), self.d.xpos[b], self.d.xmat[b], self.spec.pillow_half)
        area = bags.area_enclosed(self.cloth("case1"), self.d.xpos[b], self.d.xmat[b], self.spec.pillow_half)
        cx, cy = self.lay.bed_center
        bw, bl = self.lay.bed_size
        pp = self.d.xpos[b]
        on = abs(pp[0] - cx) < bw / 2 + 0.05 and abs(pp[1] - cy) < bl / 2 + 0.05 and pp[2] > self.lay.mattress_top
        # both measures: the slice score along the length and the area one across it (CASE_AREA)
        if putting_on(self.task):
            ok = inside >= SUCCESS[self.task] and area >= CASE_AREA[0]
        else:
            ok = inside <= SUCCESS[self.task] and area <= CASE_AREA[1]
        return {"inside": round(float(inside), 3), "area": area, "on_bed": 1.0 if on else 0.0, "success": bool(ok and on)}

    def success_rule(self) -> dict:
        on = putting_on(self.task)
        return {"inside": (">= " if on else "<= ") + str(SUCCESS[self.task]),
                "area": (">= " if on else "<= ") + str(CASE_AREA[0 if on else 1]),
                "on_bed": "the pillow on the mattress"}

    def obs(self) -> dict:
        b = self.m.body("pillow1").id
        return {"case": self.cloth("case1").round(4).ravel().tolist(),
                "pillow": np.concatenate([self.d.xpos[b], self.d.xquat[b]]).round(5).tolist(),
                "stance_dy": round(float(self.stance_dy), 4), "stance_dx": round(float(self.stance_dx), 4)}

    def update_steps(self, score: dict) -> dict:
        kinds = [self.grip_kind[s] for s in HANDS if self.pinch.held[s] or self.welded.get(s)]
        d = self.done
        if self.task == "case_off":
            for s in HANDS:
                if any(c == "case1" and self.cover_row[k] >= self.cover_rows - CLOSED_ROWS
                       for c, k in self.held_points(s)):
                    d["hold_case_end"] = True
                pc = self.d.geom_xpos[self.palm[s]]
                above, below = self.surface_above(pc), self.surface_below(pc)
                if above is not None and below is not None and above - below < 0.25:
                    d["reach_in"] = True
            if "pillow" in kinds:
                d["take_pillow"] = True
            if score["inside"] <= self.start_score["inside"] - LOSS:
                d["pull_out"] = True
            d["uncovered"] = bool(score["success"])
        else:
            if "hem" in kinds:
                d["take_opening"] = True
                if self.mouth() >= self.mouth0 + MOUTH_OPEN:
                    d["open_mouth"] = True
            if score["inside"] >= self.start_score["inside"] + LOSS:
                d["pull_over"] = True
            d["covered"] = bool(score["success"])
        steps = [{"id": k, "label": lab, "done": bool(d.get(k, False))} for k, lab in STEPS[self.task]]
        cur = next((i for i, st in enumerate(steps) if not st["done"]), len(steps) - 1)
        return {"steps": steps, "step": cur}

    def cloth_settings(self) -> dict:
        fc = self._flex["case1"]
        sol = {self.m.eq_obj1id[e]: self.m.eq_solref[e].tolist() for e in range(self.m.neq)
               if self.m.eq_type[e] == mujoco.mjtEq.mjEQ_FLEX}
        return {"linen_version": L.VERSION, "edges": self.edges, "iterations": int(self.m.opt.iterations),
                "edge_solref": {"case": sol.get(fc)},
                "friction": {"case": self.m.flex_friction[fc].round(4).tolist()},
                "case_size": list(self.spec.case_size), "case_count": list(self.spec.case_count),
                "case_gap": self.spec.case_gap, "case_mass": self.spec.case_mass,
                "case_friction": float(self.m.flex_friction[fc][0]), "pillow_half": list(self.spec.pillow_half),
                "pillow_mass": self.spec.pillow_mass,
                "case_verts": int(self.m.flex_vertnum[fc])}


def _seg_dist(p0, p1, q0, q1) -> float:
    """The least distance between segments p0-p1 and q0-q1."""
    d1, d2, r = p1 - p0, q1 - q0, p0 - q0
    a, e, f = float(d1 @ d1), float(d2 @ d2), float(d2 @ r)
    if a < 1e-12 and e < 1e-12:
        return float(np.linalg.norm(r))
    if a < 1e-12:
        s, t = 0.0, float(np.clip(f / e, 0, 1))
    else:
        c = float(d1 @ r)
        if e < 1e-12:
            s, t = float(np.clip(-c / a, 0, 1)), 0.0
        else:
            b = float(d1 @ d2)
            den = a * e - b * b
            s = float(np.clip((b * f - c * e) / den, 0, 1)) if den > 1e-12 else 0.0
            t = (b * s + f) / e
            if t < 0:
                s, t = float(np.clip(-c / a, 0, 1)), 0.0
            elif t > 1:
                s, t = float(np.clip((b - c) / a, 0, 1)), 1.0
    return float(np.linalg.norm((p0 + d1 * s) - (q0 + d2 * t)))


SWAP_GAP = 0.05   # case_swap: the new case lies flat this far past the pillow's -y end (where the old case's mouth is)
SWAP_SHIFT = 0.35  # case_swap: the pillow this much further toward the head (at CaseScene's place the new case hung
                   # over the bed's foot: the pillow is 0.55 m from it)


class SwapScene(CaseScene):
    """case_swap, the whole job in one episode: the pillow in its old case (case1, fully on, its opening at -y as in
    case_off) and a new case (case2) lying flat SWAP_GAP past the pillow's -y end, its opening turned toward the
    pillow. Take the old case off (toward +y, within the robot's reach), out of the way, and put the new one on.
    Score: the new case's enclosure and area (as case_on), and the old case's (must be <= case_off's) as old_*."""

    cloths = ("case1", "case2")
    TASKS = ("case_swap",)

    def _model_spec(self):
        self.spec = CASE_SPEC
        cx, cy = self.lay.bed_center
        bw, bl = self.lay.bed_size
        sup = {"half": [bw / 2, bl / 2, (self.lay.mattress_top + L.SHEET_T) / 2], "center": [cx, cy],
               "wall_y": self.lay.room[1], "places": [self.place()], "spare_cases": [self.spare_place()]}
        return L._side_model("case", self.spec, sup)

    def place(self) -> list:
        """The pillow SWAP_SHIFT further toward the head than CaseScene's, so the new case past its -y end lies on
        the bed (the robot's stance follows the pillow)."""
        p = super().place()
        return [p[0], round(p[1] + SWAP_SHIFT, 4), p[2]]

    def stance(self) -> np.ndarray:
        """Centred on the pillow: halfway between the old case's closed end (+y) and the new case's opening (-y),
        ~0.3 m each way (CaseScene's +0.07 left the new opening 0.29 m to the side of the right shoulder at bed
        height, out of its reach: the first swap took the old case off and then could not grip the new one)."""
        return self.stance0() + [getattr(self, "stance_dx", 0.0), getattr(self, "stance_dy", 0.0), 0]

    def stance0(self) -> np.ndarray:
        st = super().stance0()
        return np.array([st[0], self.place()[1] + getattr(self, "world", WORLD0)["stance_y"], st[2]])

    def spare_place(self) -> list:
        """The new case: past the pillow's -y end, its near side 2 cm in from the bed's edge as the pillow's is (in
        line with the pillow, 8 cm wider, it hung 6 cm over the edge and slid off under the mouth hand: random rooms
        whose new case lay further out or turned lost it before the first stroke, seed 25)."""
        px, py, pz = self.place()
        px += self.spec.case_size[0] / 2 - self.spec.pillow_half[0]
        return [round(px, 4), round(py - self.spec.pillow_half[1] - SWAP_GAP - self.spec.case_size[1] / 2, 4), pz]

    def _key(self, name: str) -> Path:
        return super()._key(name).with_name(f"swap-{super()._key(name).name}")

    def start_state(self, task: str, seed: int) -> dict:
        st = self._swap_state()
        return self._jitter(st, seed) if seed else st        # CaseScene._jitter, case2 the spare (seed 0: as prepared)

    def spare(self) -> str | None:
        return "case2"

    def _swap_state(self) -> dict:
        path = self._key("case_swap")
        if path.exists():
            return json.loads(path.read_text())
        st = CaseScene._off_state(self)                       # the old case on the pillow, as case_off
        size, count, _ = self._bag_dims()
        P, _, _, _ = bags.bag_points(size, count, 0.012)       # the new case flat, its opening (-y) turned to +y
        P = P * [-1, -1, 1] + [*self.spare_place()[:2], self.lay.mattress_top + L.SHEET_T + 0.02]
        mujoco.mj_resetData(self.m, self.d)
        self._constraints()
        self._park()
        L.apply(self.m, self.d, {**st, "case2": P.tolist()})
        out = self._settled(2.0)
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out))
        return out

    def _settled(self, secs: float) -> dict:
        out = super()._settled(secs)
        out["case2"] = self.cloth("case2").round(5).tolist()
        return out

    def reset(self, task: str | None = None, seed: int = 0):
        super().reset(task, seed)
        self.bag = "case2"
        self.mouth0 = self.mouth("case2")

    def score(self) -> dict:
        b = self.m.body("pillow1").id
        args = (self.d.xpos[b], self.d.xmat[b], self.spec.pillow_half)
        new, old = self.cloth("case2"), self.cloth("case1")
        inside, area = bags.enclosed(new, *args), bags.area_enclosed(new, *args)
        old_in, old_area = bags.enclosed(old, *args), bags.area_enclosed(old, *args)
        cx, cy = self.lay.bed_center
        bw, bl = self.lay.bed_size
        pp = self.d.xpos[b]
        on = abs(pp[0] - cx) < bw / 2 + 0.05 and abs(pp[1] - cy) < bl / 2 + 0.05 and pp[2] > self.lay.mattress_top
        ok = (inside >= SUCCESS["case_swap"] and area >= CASE_AREA[0] and old_in <= SUCCESS["case_off"]
              and old_area <= CASE_AREA[1])
        return {"inside": round(float(inside), 3), "area": area, "old_inside": round(float(old_in), 3),
                "old_area": old_area, "on_bed": 1.0 if on else 0.0, "success": bool(ok and on)}

    def success_rule(self) -> dict:
        return {"inside": f">= {SUCCESS['case_swap']} (the new case)", "area": f">= {CASE_AREA[0]} (the new case)",
                "old_inside": f"<= {SUCCESS['case_off']}", "old_area": f"<= {CASE_AREA[1]}",
                "on_bed": "the pillow on the mattress"}

    def obs(self) -> dict:
        return {**super().obs(), "case2": self.cloth("case2").round(4).ravel().tolist()}

    def update_steps(self, score: dict) -> dict:
        kinds = {s: self.grip_kind[s] for s in HANDS if self.pinch.held[s] or self.welded.get(s)}
        d = self.done
        for s in HANDS:
            if any(c == "case1" and self.cover_row[k] >= self.cover_rows - CLOSED_ROWS for c, k in self.held_points(s)):
                d["hold_case_end"] = True
            if kinds.get(s) == "hem" and any(c == "case2" for c, _ in self.held_points(s)):
                d["take_opening"] = True
        if score["old_inside"] <= SUCCESS["case_off"] and score["old_area"] <= CASE_AREA[1]:
            d["old_off"] = True
        if score["inside"] >= self.start_score["inside"] + LOSS:
            d["pull_over"] = True
        d["covered"] = bool(score["success"])
        steps = [{"id": k, "label": lab, "done": bool(d.get(k, False))} for k, lab in STEPS[self.task]]
        cur = next((i for i, st in enumerate(steps) if not st["done"]), len(steps) - 1)
        return {"steps": steps, "step": cur}


def kind_of(task: str) -> str:
    return "case" if task.startswith("case") else "cover"


def make_scene(task: str, threads: int = 0, edges: bool = True, iterations: int | None = None) -> Scene:
    cls = SwapScene if task == "case_swap" else CaseScene if kind_of(task) == "case" else Scene
    return cls(threads=threads, edges=edges, iterations=iterations)


class HandViz:
    """Two Dex5-1 hands on mocap wrists, never stepped: only their kinematics, to draw the fingers between open and
    pinch (dex5.hand_pose) wherever the physics puts the wrists."""

    def __init__(self):
        s = mujoco.MjSpec()
        for side in HANDS:
            s.worldbody.add_body(name=f"{side}_wrist_yaw_link", mocap=True, pos=[0, 0, 2.0])
        dex5.graft(s, "g1")
        self.m = s.compile()
        self.d = mujoco.MjData(self.m)
        self.mocap = {side: int(self.m.body(f"{side}_wrist_yaw_link").mocapid[0]) for side in HANDS}
        self.qadr = {side: [self.m.jnt_qposadr[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT,
                                                                 f"{side}_hand_{j}_joint")] for j in dex5.JOINTS]
                     for side in HANDS}
        self.close = {side: 0.0 for side in HANDS}

    def update(self, wrists: dict, grip: dict, dt: float = 1 / HZ):
        for side in HANDS:
            # the fingers close in about 0.2 s, as the PD-driven ones did on the bench
            g = float(grip.get(side, 0.0))
            self.close[side] += float(np.clip(g - self.close[side], -dt / 0.2, dt / 0.2))
            self.d.mocap_pos[self.mocap[side]] = wrists[side]["pos"]
            self.d.mocap_quat[self.mocap[side]] = wrists[side]["quat"]
            self.d.qpos[self.qadr[side]] = dex5.hand_pose(side, self.close[side])
        mujoco.mj_kinematics(self.m, self.d)


def scene_message(sc: Scene, hv: HandViz) -> dict:
    """stream.scene of the physics (bed, cloth) and the drawn hands, merged: the hands' bodies after the physics'."""
    a = stream.scene(sc.m, sc.d, "teleop")
    b = stream.scene(hv.m, hv.d, "hands")
    nb = len(a["bodies"])
    geoms = a["geoms"] + [dict(g, body=(g["body"] + nb if g["body"] >= 0 else -1),
                               **({"mesh": "h" + g["mesh"]} if "mesh" in g else {})) for g in b["geoms"]]
    meshes = dict(a["meshes"], **{"h" + k: v for k, v in b["meshes"].items()})
    msg = {"type": "scene", "title": "teleop", "geoms": geoms, "meshes": meshes, "flex": a["flex"],
           "bodies": a["bodies"] + b["bodies"]}
    return msg, (a["_moving"], b["_moving"])


def frame_bodies(sc: Scene, hv: HandViz, moving) -> list:
    out = []
    for (m, d), mv in ((( sc.m, sc.d), moving[0]), ((hv.m, hv.d), moving[1])):
        if mv:
            out += np.round(np.concatenate([d.xpos[mv], d.xquat[mv]], axis=1).ravel(), 4).tolist()
    return out


def _speed():
    import time
    out = {}
    for task in TASKS:
        sc = Scene()
        t0 = time.time()
        sc.reset(task)
        t1 = time.time()
        home = sc.home()
        # the right hand sweeps over the cloth and presses on it, the left one holds still
        for k in range(150):
            a = {s: dict(home[s]) for s in HANDS}
            a["right"]["pos"] = [1.3 + 0.3 * np.sin(k / 20), 5.6 + 0.4 * np.cos(k / 25), 0.6]
            sc.tick(a)
        t2 = time.time()
        out[task] = {"reset_s": round(t1 - t0, 2), "rtf": round(150 / HZ / (t2 - t1), 2), "ncon": int(sc.d.ncon),
                     "nefc": int(sc.d.nefc), "start": sc.start_score, "end": sc.score()}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if "--speed" in sys.argv:
        _speed()
