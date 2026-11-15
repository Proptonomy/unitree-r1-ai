"""A task's world and the robot in it: the G1 of avp/mac/g1_live.py, its Mapper, its IK, its Walker, its pinch (avp/mac/house.py), unchanged. Simulation only.

TaskMirror is G1Mirror with a task's props in the house and the pinch knowing them. What a person sends and what a trained policy sends go through
the same G1Mirror.step: a policy's numbers enter where Mapper's and Walker's come out (PolicyInput), so nothing downstream can differ.

The pinch is house.py's: a closed hand near a thing welds it to the hand. That's an assumed grip, not a grasp a hand has been shown to make; contact and
the thing's weight are physics, and house.hold_at's spring keeps a standing robot where it stands, which a real one wouldn't have. R1AI_REALISM takes the spring away, limits the grip,
randomizes the dynamics and softens the pillow and the laundry: see REALISM_ALL below.
"""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

os.environ.setdefault("R1AI_G1_POLICY", "groot")
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT / "avp/mac"), str(ROOT / "sim/teleop"), str(ROOT / "sim/household")]

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import apartment as A  # noqa: E402
import dex5  # noqa: E402
import g1_live as L  # noqa: E402
import house  # noqa: E402
import manip  # noqa: E402
import retarget as RT  # noqa: E402
import sim as S  # noqa: E402
import tasks as T  # noqa: E402

SIDES = ("left", "right")
BUILTIN = {"pillow", "sponge", "laundry"}       # apartment.py and house.py make these; a task moves them
LOOSE_PREFIXES = ("crumb", "tcrumb", "rubbish", "item")
# a pinch takes what's this close to the point between the fingers, from that point to the thing's surface. house.py's is 0.11, about the size of the hand: with that a hand hovering 11 cm off takes hold, and a demonstration replayed blind
# passed as often as a trained policy, the hand being near enough whatever it did. 0.06 asks for the hand to be at the thing.
GRIP_REACH = float(os.environ.get("R1AI_GRIP_REACH", "0.06"))
# the grip's time constant, s. 0.02 stiff: a weld with no give turns tracking errors into forces no hand makes (docs/g1-whole-body-control.md, batch 129: 0.2 s cut them 3-5 times and the placements still worked)
GRIP_SOFT = float(os.environ.get("R1AI_GRIP_SOFT", "0.2"))
# ---- realism: what each switch takes away or adds, R1AI_REALISM=spring_off,grip_limits,dyn_rand,soft (or all). Off by default: the numbers before 2026-11-09 08:30 are with none of them.
REALISM_ALL = ("spring_off", "grip_limits", "dyn_rand", "soft")
GRIP_N = float(os.environ.get("R1AI_GRIP_N", "35"))   # N a hand holds in tension or sideways: the Dex5's palm-down rating (docs/g1-whole-body-control.md, batch 120); R1AI_GRIP_N sweeps other hands
GRIP_SCALE = GRIP_N / 35.0      # the cloth pinch and fist limits (manip.SLIP_N 20 N, FIST_N 40 N) scale with it, so cloth tasks feel the same hand
manip.FIST_N = 40.0 * GRIP_SCALE
# R1AI_HAND_KG: each hand's mass in kg (the Dex5 as modelled is about 1 kg); unset leaves the model as it was. Hand comparison sweep: docs/hand-sweep.md
HAND_KG = float(os.environ["R1AI_HAND_KG"]) if os.environ.get("R1AI_HAND_KG") else None
G1_VARIANT = os.environ.get("R1AI_G1_VARIANT", "")      # "basic_23dof": cap knee & hip_roll torque to 90 N m (docs/g1-basic-arm-control.md)
GRIP_NM = 5.0           # N m about the hand: the wrist motor's rating in this model
PALM_MU = 0.8           # pressing a thing down, the palm holds it sideways too: allowed sideways force is GRIP_N + PALM_MU x the push
SLIP_TICKS = 3          # over the limit this many 20 ms ticks in a row: the thing slips in the hand
SLIP_LOST_M, SLIP_LOST_RAD = 0.05, 0.6      # slipped this far from where it was taken: the hand has lost it
HINGE = {"pillow": (1.5, 0.05), "laundry": (1.0, 0.03)}    # N m/rad, N m s: three sections, guessed stiffness; linen.py's pillow_k idea, batch 122 used 1-4
DYN = {"friction_props": (0.7, 1.3), "friction_world": (0.8, 1.2), "mass_props": (0.7, 1.3), "size_props": (0.92, 1.08), "motor_arms": (0.8, 1.05), "motor_legs": (0.9, 1.05),
       "latency_ticks": (0, 3)}      # uniform per attempt; latency in 20 ms ticks, on the arm and hand commands


def realism() -> set:
    v = {x.strip() for x in os.environ.get("R1AI_REALISM", "").split(",") if x.strip()}
    if "all" in v:
        v = set(REALISM_ALL)
    bad = v - set(REALISM_ALL)
    if bad:
        raise ValueError(f"R1AI_REALISM: {sorted(bad)}; known {REALISM_ALL}")
    return v


_HOLD_AT = house.hold_at


def _hold_at(d, body, base, yaw, home):
    """house.hold_at's spring at the pelvis, unless spring_off: then the robot stands on its own feet and its balance policy, as a real one does."""
    if "spring_off" in realism():
        d.xfrc_applied[body] = 0
        return
    _HOLD_AT(d, body, base, yaw, home)


house.hold_at = _hold_at

ONE_TO_ONE = dict(human_arm_m=RT.Geometry.robot_arm_m)       # as xr_server's --house: at the robot's own scale a person's hand at their waist leaves its hand 25 cm above a bed


def _add_prop(spec: mujoco.MjSpec, p: dict):
    wb = spec.worldbody
    b = wb.add_body(name=p["name"], pos=p["pos"])
    if p["fixed"] and p.get("yaw"):
        b.quat = [np.cos(p["yaw"] / 2), 0, 0, np.sin(p["yaw"] / 2)]
    if not p["fixed"]:
        b.add_freejoint()
    if p["kind"] == "open_box":
        for part, c, h in p["parts"]:
            b.add_geom(name=f'{p["name"]}_{part}', type=mujoco.mjtGeom.mjGEOM_BOX, pos=list(c), size=list(h), rgba=p["rgba"])
        return
    kind = {"box": mujoco.mjtGeom.mjGEOM_BOX, "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER}[p["kind"]]
    half = (*p["half"], 0)[:3]
    kw = {} if p["fixed"] else {"mass": p["mass"]}
    if p.get("hinged"):
        # three sections along x, the named one in the middle, an end hinged to each side (droop and turn) on a spring: it sags from a hand and folds over an edge, as a pillow or a pile of
        # laundry does and a box doesn't. Still not cloth: no section bends within itself
        k, damp = p["hinged"]
        hx, hy, hz = half
        part = [hx / 3, hy, hz]
        b.add_geom(name=p["name"], type=kind, size=part, rgba=p["rgba"], friction=p["friction"], mass=p["mass"] / 3)
        for sign, tag in ((1.0, "a"), (-1.0, "b")):
            c = b.add_body(name=f'{p["name"]}_{tag}', pos=[sign * 2 * hx / 3, 0, 0])
            for jn, axis in (("droop", [0, 1.0, 0]), ("turn", [0, 0, 1.0])):
                c.add_joint(name=f'{p["name"]}_{tag}_{jn}', type=mujoco.mjtJoint.mjJNT_HINGE, axis=axis, pos=[-sign * hx / 3, 0, 0], stiffness=[k], damping=[damp],
                            range=[-1.3, 1.3], limited=mujoco.mjtLimited.mjLIMITED_TRUE)
            c.add_geom(name=f'{p["name"]}_{tag}', type=kind, size=part, rgba=p["rgba"], friction=p["friction"], mass=p["mass"] / 3)
        return
    b.add_geom(name=p["name"], type=kind, size=list(half), rgba=p["rgba"], friction=p["friction"], **kw)
    if p.get("hold") is not None:        # held at one point, free to swivel, like the sponge: what it's pressed on lays it flat
        b.add_site(name=f'{p["name"]}_hold', pos=[0, 0, p["hold"]], size=[0.005, 0, 0])
        manip.TOOL_HOLD[p["name"]] = ("ball", [0.0, 0.0, p["hold"]])


def tools_of(task: dict) -> dict:
    """Things a hand can grip: name -> half sizes. A cylinder's box around it. A hinged thing is gripped by its middle section."""
    out = {}
    soft = "soft" in realism()
    for p in task["props"]:
        if p.get("tool"):
            h = p["half"]
            out[p["name"]] = (h[0], h[0], h[1]) if p["kind"] == "cylinder" else tuple(h)
            if soft and p["name"] in HINGE:
                out[p["name"]] = (h[0] / 3, h[1], h[2])
    return out


def package_tools(m: mujoco.MjModel) -> dict:
    """What a hand can grip in a compiled world package: the bodies with grip welds, and their boxes from their geoms."""
    out = {}
    for e in range(m.neq):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_EQUALITY, e) or ""
        if name.startswith("grip_left_"):
            tool = name[len("grip_left_"):]
            b = m.body(tool).id
            g = int(m.body_geomadr[b])
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER:
                out[tool] = (float(m.geom_size[g][0]), float(m.geom_size[g][0]), float(m.geom_size[g][1]))
            else:
                out[tool] = tuple(float(v) for v in m.geom_size[g])
    return out


def add_robot_and_grips(spec: mujoco.MjSpec, tools, sheet_vertices: int = 0) -> mujoco.MjSpec:
    """The G1 with five-finger hands, grasp sites, the grip constraints, arms that pass through cloth: as house.build_spec does it. For worldbuilder's
    physics/g1.mjb: call it on a world's spec with the movables a hand can grip."""
    g1 = L.g1_with_hands(True)
    manip.add_grasp_sites(g1)
    for side in SIDES:
        g1.site(f"{side}_grasp").pos = dex5.GRASP[side]
    spec.worldbody.add_frame().attach_body(g1.body("pelvis"), "", "")
    if sheet_vertices:
        manip.add_pinch_constraints(spec, "sheet", sheet_vertices)
    for tool in tools:
        for side in SIDES:
            manip.add_tool_weld(spec, tool, side)
    S._arms_through_cloth(spec, "g1")
    return spec


def hand_bodies(m: mujoco.MjModel, side: str) -> list[int]:
    """The bodies of one hand: everything below the wrist's last link, not that link (it is the wrist motor's)."""
    wrist = m.body(f"{side}_wrist_yaw_link").id
    out = []
    for b in range(m.nbody):
        p = int(m.body_parentid[b])
        while p not in (0, wrist):
            p = int(m.body_parentid[p])
        if p == wrist:
            out.append(b)
    return out


def scale_hands(m: mujoco.MjModel, kg: float | None = HAND_KG) -> mujoco.MjModel:
    """Each hand weighs `kg` (masses and inertias scaled together), the derived constants recomputed. A no-op when kg is None."""
    if G1_VARIANT == "basic_23dof":
        for i in range(m.nu):
            nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or ""
            if any(k in nm for k in ("knee", "hip_roll")):
                m.actuator_ctrlrange[i] = np.clip(m.actuator_ctrlrange[i], -90.0, 90.0)
    if kg is None:
        return m
    for side in SIDES:
        bodies = hand_bodies(m, side)
        k = kg / float(m.body_mass[bodies].sum())
        m.body_mass[bodies] *= k
        m.body_inertia[bodies] *= k
    mujoco.mj_setConst(m, mujoco.MjData(m))
    return m


def build_procedural_model(task: dict) -> mujoco.MjModel:
    """Generic room (floor + outer walls + this task's furniture and props) for multi-layout procedural training."""
    spec = mujoco.MjSpec.from_string("""<mujoco model="procedural_room">
      <option timestep="0.004" integrator="implicitfast" iterations="30" ls_iterations="8"/>
      <visual><global offwidth="1920" offheight="1080"/></visual>
      <worldbody>
        <light pos="0 0 3.2" dir="0 0 -1" diffuse="0.85 0.85 0.85"/>
        <geom name="floor" type="plane" size="10 10 0.1" rgba="0.76 0.72 0.66 1" friction="1.0 0.01 0.001"/>
        <geom name="wall_n" type="box" pos="0 7.5 1.2" size="7.5 0.08 1.2" rgba="0.9 0.9 0.88 1"/>
        <geom name="wall_s" type="box" pos="0 -7.5 1.2" size="7.5 0.08 1.2" rgba="0.9 0.9 0.88 1"/>
        <geom name="wall_e" type="box" pos="7.5 0 1.2" size="0.08 7.5 1.2" rgba="0.9 0.9 0.88 1"/>
        <geom name="wall_w" type="box" pos="-7.5 0 1.2" size="0.08 7.5 1.2" rgba="0.9 0.9 0.88 1"/>
      </worldbody>
    </mujoco>""")
    soft = "soft" in realism()
    for p in task["props"]:
        if soft and not p["fixed"] and p["name"] in HINGE:
            _add_prop(spec, {**p, "hinged": HINGE[p["name"]]})
        else:
            _add_prop(spec, p)
    add_robot_and_grips(spec, tools_of(task), 0)
    return scale_hands(spec.compile())


def build_model(task: dict) -> mujoco.MjModel:
    """The synthetic apartment, unfurnished (the physics a browser runs: colliders, no meshes), with this task's props, and the cloth only if the task wants it."""
    sheet = "sheet" in task.get("cloth", ())
    spec = A.build(house.LAYOUT, sheet=sheet, dirt=False, rooms=house.ROOMS, furnish=False)
    house._stairs(spec)
    task_props = {p["name"] for p in task["props"]}
    soft = "soft" in realism()
    for p in task["props"]:
        if p["name"] not in BUILTIN:
            _add_prop(spec, p)
        elif soft and p["name"] in HINGE:       # the apartment's own box, replaced by a softer one
            spec.delete(spec.body(p["name"]))
            _add_prop(spec, {**p, "hinged": HINGE[p["name"]]})
    if "pillow" not in task_props:      # out of the way on the floor: an unused pillow on the sheet would be dragged with it
        spec.body("pillow").pos = [0.45, 2.75, 0.07]
    S._freeze_props(spec, keep=tuple(task_props) + LOOSE_PREFIXES)
    n = sum(1 for b in spec.bodies if b.name.startswith("sheet_") and b.name[6:].isdigit())
    add_robot_and_grips(spec, tools_of(task), n)
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1920, 1080
    return scale_hands(spec.compile())


_cache: dict = {}
_ORIG: dict = {}            # model id -> its arrays as built, before dyn_rand
_BODY_HOME: dict = {}       # where a moved body started, before any task moved it in this process


def build_world_model(task: dict) -> mujoco.MjModel:
    """A world package's colliders (avp/worlds/FORMAT.md) with this task's props and the G1. On this machine only: worlds from real plans don't leave it. Its own movables stay put as fixed things, those a task brings replace them."""
    spec = mujoco.MjSpec.from_file(str(Path(task["world_dir"]) / "scene.xml"))
    spec.option.timestep = 0.004        # as the synthetic apartment, what the policies learned on
    names = {p["name"] for p in task["props"]}
    for b in list(spec.bodies):
        if b.name in names:
            spec.delete(b)
    for p in task["props"]:
        _add_prop(spec, p)
    S._freeze_props(spec, keep=tuple(names))
    add_robot_and_grips(spec, tools_of(task), 0)
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1920, 1080
    return scale_hands(spec.compile())


def model_for(task: dict) -> tuple[mujoco.MjModel, str]:
    """(model, hash), once per process and task. The hash is taken before anything sets a grip: grips write the model's eq_data."""
    key = (task.get("world_dir"), task.get("layout_id"), task["id"], "soft" in realism(), G1_VARIANT)
    if key not in _cache:
        if task.get("world_dir"):
            m = build_world_model(task)
        elif task.get("layout_id"):
            m = build_procedural_model(task)
        else:
            m = build_model(task)
        size = mujoco.mj_sizeModel(m)
        buf = np.empty(size, np.uint8)
        mujoco.mj_saveModel(m, None, buf)
        _cache[key] = (m, hashlib.sha256(buf.tobytes()).hexdigest()[:16])
    return _cache[key]


def rest_wrist(side: str, g: RT.Geometry) -> tuple[np.ndarray, np.ndarray]:
    """Where a hand waits, in Mapper's frame, and how it's turned: down at the side, fingers down."""
    import person as P
    return np.array([g.robot_shoulder_x, (1 if side == "left" else -1) * 0.22, g.robot_shoulder_z - 0.3]), P.tilt_down(P.PALM_DOWN[side], 1.2)


class TaskHands(house.Hands):
    """house.Hands with a task's things to grip, and no cloth when the task has none."""

    def __init__(self, m: mujoco.MjModel, tools: dict | None = None):
        self.m = m
        self.has_cloth = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, "sheet") >= 0
        self.pinch = manip.Pinch(m, ["sheet"] if self.has_cloth else [])
        self.sizes = tools if tools is not None else {}
        self.tool = {t: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, t) for t in self.sizes}
        self.holding = {"left": None, "right": None}
        # A thing a hand can grip doesn't collide with the arms and hands. Held, the fingers pushed against the weld and letting go fired it across the room (measured: 0.8 m). Reached for, the hand's hull,
        # bigger than a real hand's fingers round a cup, knocked it 1-3 m. So the hand goes round it, which is what fingers do and a hull can't; it still collides with the world and the robot's body.
        self.geoms = {t: np.flatnonzero(m.body_rootid[m.geom_bodyid] == b) for t, b in self.tool.items()}
        for g in self.geoms.values():
            m.geom_contype[g] = 2      # out of the arms' mask (contype 8, conaffinity 9), in the world's (conaffinity 1)
        self.wrist = {s: m.body(f"{s}_wrist_yaw_link").id for s in ("left", "right")}
        # how much the assumed grip is asked to do: the gap it closes when it takes hold, the force and torque it then carries. Dex5's rating palm down is about 35 N, the wrist motor's 5 N m
        self.grip_gap = 0.0
        self.peak_n = 0.0
        self.peak_nm = 0.0
        self.eq = {(s, t): mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, f"grip_{s}_{t}") for s in ("left", "right") for t in self.tool}
        self.limits = "grip_limits" in realism()
        self.over = {"left": 0, "right": 0}
        self.taken = {"left": None, "right": None}      # the thing's pose in the hand when it was taken: how far it has slipped since
        self.slips = 0
        self.lost = 0

    def forget(self):
        super().forget()
        self.over = {"left": 0, "right": 0}
        self.taken = {"left": None, "right": None}

    def _in_hand(self, d, side: str, tool: str) -> tuple[np.ndarray, np.ndarray]:
        w, b = self.wrist[side], self.tool[tool]
        Rw = d.xmat[w].reshape(3, 3)
        return Rw.T @ (d.xpos[b] - d.xpos[w]), Rw.T @ d.xmat[b].reshape(3, 3)

    def _limit(self, d, side: str, held: str, rows: np.ndarray):
        """A hold over what a hand can do slips: the weld is re-made where the thing now is, so it gives way. Slipped far enough, it's lost.
        efc_force is the force on the hand: its +z is the hand pressing the thing down, which the palm carries and isn't limited."""
        f = d.efc_force[rows[:3]]
        push = max(0.0, float(f[2]))
        pull = float(np.linalg.norm([f[0], f[1], min(0.0, float(f[2]))]))
        torque = float(np.linalg.norm(d.efc_force[rows[3:6]])) if len(rows) >= 6 else 0.0
        if pull > GRIP_N + PALM_MU * push or torque > GRIP_NM:
            self.over[side] += 1
        else:
            self.over[side] = 0
        if self.over[side] < SLIP_TICKS:
            return
        self.over[side] = 0
        self.slips += 1
        manip.grip_tool(self.m, d, held, side, soft=GRIP_SOFT)
        p0, R0 = self.taken[side]
        p1, R1 = self._in_hand(d, side, held)
        angle = float(np.arccos(np.clip((np.trace(R0.T @ R1) - 1) / 2, -1, 1)))
        if self.m.eq_type[self.eq[(side, held)]] == mujoco.mjtEq.mjEQ_CONNECT:
            angle = 0.0     # a sponge or a brush is held at a point and turns in the hand by design: only how far it has slid counts
        if np.linalg.norm(p1 - p0) > SLIP_LOST_M or angle > SLIP_LOST_RAD:
            manip.grip_tool(self.m, d, held, side, on=False)
            self.holding[side] = "nothing"
            self.lost += 1

    def update(self, d, closed: dict):
        for side, held in self.holding.items():
            if held in self.tool:
                rows = np.nonzero((d.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY) & (d.efc_id == self.eq[(side, held)]))[0]
                if len(rows) >= 3:
                    self.peak_n = max(self.peak_n, float(np.linalg.norm(d.efc_force[rows[:3]])))
                if len(rows) >= 6:
                    self.peak_nm = max(self.peak_nm, float(np.linalg.norm(d.efc_force[rows[3:6]])))
                if self.limits and len(rows) >= 3:
                    self._limit(d, side, held, rows)
        if self.limits and self.has_cloth:
            self.slips += len(self.pinch.slip(d, limit=manip.SLIP_N * GRIP_SCALE))       # manip's own: 20 N a pinched point, 40 N a fist (x GRIP_SCALE)
        super().update(d, closed)

    def _grip(self, d, side: str) -> str | None:
        at = d.site_xpos[self.pinch.site[side]]
        taken = set(self.holding.values())
        gaps = []
        for t, b in self.tool.items():
            if t not in taken:
                inside = d.xmat[b].reshape(3, 3).T @ (at - d.xpos[b])
                gaps.append((float(np.linalg.norm(np.maximum(np.abs(inside) - np.array(self.sizes[t]), 0.0))), t))
        if gaps:
            gap, tool = min(gaps)
            if gap < GRIP_REACH:
                self.grip_gap = max(self.grip_gap, gap)
                manip.grip_tool(self.m, d, tool, side, soft=GRIP_SOFT)
                self.taken[side] = self._in_hand(d, side, tool)
                self.over[side] = 0
                return tool
        if self.has_cloth and self.pinch.close(d, side, cloths=["sheet"], radius=house.CLOTH_R):
            return "sheet"
        return None

    def is_held(self, name: str) -> bool:
        return name in self.holding.values()


class TaskMirror(L.G1Mirror):
    """A G1Mirror for one attempt: the task's model, the robot where the seed puts it, the props where the seed puts them."""

    def __init__(self, task: dict, seed: int, video: str | None = None, walk: bool = True, size=(960, 720), start_noise: float = 1.0, model: tuple | None = None, home: tuple | None = None):
        """model: (MjModel, hash) already built, e.g. a world package's physics/<robot>.mjb. home: (x, y, yaw) where a task has no `stand` of its own, as a world.json task with a spawn."""
        model, self.model_hash = model or model_for(task)
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.task = task = self._move_target(task, model, start_noise)
        self.realism = realism()
        tools = tools_of(task) if task.get("props") else package_tools(model)
        self.dyn = self._randomize(model, task, tools)
        self.latency = int(self.dyn.get("latency_ticks", 0))
        self._queue: list = []
        keep_build, keep_hands = L.build_house, house.Hands
        L.build_house = lambda five=False: model
        house.Hands = lambda m: TaskHands(m, tools)
        try:
            super().__init__(RT.Geometry(**ONE_TO_ONE), anchor="head", crouch=True, size=size, video=video, in_house=True, five_fingers=True, walk=walk)
        finally:
            L.build_house, house.Hands = keep_build, keep_hands
        st = task.get("stand") or {"x": home[0], "y": home[1], "yaw": home[2]}
        j = st.get("jitter", 0.0)
        ja, jb = (j, j) if isinstance(j, (int, float)) else j        # along the working edge, away from it
        ja, jb = self.rng.uniform(-ja, ja) * start_noise, self.rng.uniform(-jb, jb) * start_noise
        c, s_ = np.cos(st["yaw"]), np.sin(st["yaw"])
        self.home = (st["x"] + s_ * ja + c * jb, st["y"] - c * ja + s_ * jb, st["yaw"] + self.rng.uniform(-1, 1) * float(st.get("yaw_jitter", 0.0)) * start_noise)
        self.r.place(self.d, *self.home)
        self.d.qpos[self.r.qadr] = self.r.default
        self.starts = self._place_props(start_noise)
        mujoco.mj_forward(self.m, self.d)
        self._arms_at_rest()
        self.last_targets = None
        self.map.update = self._capture(self.map.update)
        self.settle(3.0 if task.get("cloth") else 1.0)

    def _move_target(self, task: dict, m: mujoco.MjModel, noise: float) -> dict:
        """A task whose target moves per seed: its fixed bodies moved in the model (shared in this process, so set every time, before Walker reads the colliders), its numbers in a copy of the task."""
        spec = task.get("moved")
        if not spec:
            return task
        import json as _json
        dx, dy = (self.rng.uniform(-h, h) * noise for h in spec["half"])
        out = _json.loads(_json.dumps(task))
        out["moved"]["offset"] = [float(dx), float(dy)]
        by = {p["name"]: p for p in task["props"]}
        for name in spec["bodies"]:
            b = m.body(name).id
            home = by[name]["pos"][:2] if name in by else _BODY_HOME.setdefault((id(m), name), m.body_pos[b][:2].copy().tolist())
            m.body_pos[b][:2] = (home[0] + dx, home[1] + dy)
        out["success"]["region"]["center"][0] += dx
        out["success"]["region"]["center"][1] += dy
        pl = out["plan"]
        pl["release_xy"] = [pl["release_xy"][0] + dx, pl["release_xy"][1] + dy]
        for w in pl["walk_to"] if isinstance(pl["walk_to"], list) else [pl["walk_to"]]:
            w["x"] += dx
            w["y"] += dy
        return out

    def _randomize(self, m: mujoco.MjModel, task: dict, tools: dict) -> dict:
        """dyn_rand: per attempt, from the seed but its own stream, so the starts are the same with and without it. The model is shared in this process: put back first, every time."""
        key = id(m)
        if key not in _ORIG:
            _ORIG[key] = {k: getattr(m, k).copy() for k in ("geom_friction", "body_mass", "body_inertia", "geom_size", "geom_rbound", "geom_aabb", "actuator_ctrlrange")}
            # body_pos only for the bodies hanging off a thing (a hinged pillow's ends): the bin and the basket are moved per seed (_move_target), before this, and must stay moved
            hangers = np.flatnonzero((m.body_rootid != np.arange(m.nbody)) & (m.body_weldid != 0) & (m.body_rootid != m.body("pelvis").id))
            _ORIG[key]["hangers"] = (hangers, m.body_pos[hangers].copy())
        for k, v in _ORIG[key].items():
            if k == "changed":
                continue
            if k == "hangers":
                m.body_pos[v[0]] = v[1]
            else:
                getattr(m, k)[:] = v
        self.size_scale = {}
        if "dyn_rand" not in self.realism:
            if _ORIG[key].get("changed"):
                mujoco.mj_setConst(m, mujoco.MjData(m))
                _ORIG[key]["changed"] = False
            return {}
        _ORIG[key]["changed"] = True
        rng = np.random.default_rng(self.seed + 7777)
        u = lambda k: float(rng.uniform(*DYN[k]))  # noqa: E731
        out = {"friction_world": u("friction_world"), "motor_arms": u("motor_arms"), "motor_legs": u("motor_legs"), "latency_ticks": int(rng.integers(DYN["latency_ticks"][0], DYN["latency_ticks"][1] + 1))}
        world_geoms = m.body_weldid[m.geom_bodyid] == 0
        m.geom_friction[world_geoms, 0] *= out["friction_world"]
        for p in task.get("props", ()):
            if p["fixed"]:
                continue
            b = m.body(p["name"]).id
            bodies = np.flatnonzero(m.body_rootid == b)
            geoms = np.flatnonzero(np.isin(m.geom_bodyid, bodies))
            f, mass, size = u("friction_props"), u("mass_props"), u("size_props")
            m.geom_friction[geoms, 0] *= f
            m.body_mass[bodies] *= mass * size ** 3
            m.body_inertia[bodies] *= mass * size ** 5
            m.geom_size[geoms] *= size
            m.geom_rbound[geoms] *= size
            m.geom_aabb[geoms, 3:] *= size
            m.geom_aabb[geoms, :3] *= size
            child = bodies[bodies != b]
            m.body_pos[child] *= size
            self.size_scale[p["name"]] = size
            if p["name"] in tools:
                tools[p["name"]] = tuple(float(v) * size for v in tools[p["name"]])
            out[p["name"]] = {"friction": round(f, 3), "mass": round(mass, 3), "size": round(size, 3)}
        names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or "" for i in range(m.nu)]
        for i, n in enumerate(names):
            if any(w in n for w in ("shoulder", "elbow", "wrist")):
                m.actuator_ctrlrange[i] *= out["motor_arms"]
            elif any(w in n for w in ("hip", "knee", "ankle", "waist")):
                m.actuator_ctrlrange[i] *= out["motor_legs"]
        # masses changed: the constants derived from them (inverse weights the soft constraints scale by, subtree masses) must follow, or a grip's weld goes unstable and MuJoCo resets
        # the whole state, the robot to the origin (seen: rubbish_to_bin 11/142)
        mujoco.mj_setConst(m, mujoco.MjData(m))
        return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items()}

    def _arms_at_rest(self):
        """Arms down at the sides from the first tick. The model's zero pose has the forearms out ahead, over a counter 18 cm away, and a hand that starts there has nowhere to go but through it."""
        base, yaw = self.base()
        Rz = RT.rotz(yaw)
        wrists = {}
        for s in SIDES:
            p, R = rest_wrist(s, self.map.g)
            wrists[s] = (base + Rz @ (p - np.array([0, 0, 0.793])), RT.mat_to_quat_wxyz(Rz @ R))
        self.arm_q = {s: np.array(self.d.qpos[self.r.qadr[self.r.arms[s]]]) for s in SIDES}
        self.arm_q = self.ik.solve(self.d.qpos, self.arm_q, wrists, {}, iters=60)
        for s in SIDES:
            self.d.qpos[self.r.qadr[self.r.arms[s]]] = self.arm_q[s]
            for i, q in zip(self.r.arms[s], self.arm_q[s]):
                self.r.arm_override[i] = float(q)
        mujoco.mj_forward(self.m, self.d)

    def _capture(self, update):
        """last_targets is what was asked for, what a recording keeps; the robot gets it `latency` ticks later."""
        def run(head, hands, dt=0.02):
            self.last_targets = update(head, hands, dt)
            if not self.latency:
                return self.last_targets
            self._queue.append(self.last_targets)
            del self._queue[:-(self.latency + 1)]
            return self._queue[0]
        return run

    def _place_props(self, noise: float) -> dict:
        """Where this seed starts each free prop. A task's own jitter; crumbs anywhere in their area."""
        m, d = self.m, self.d
        out = {}
        frame = T.Frame.from_dict(self.task.get("plan", {}).get("frame"))
        for p in self.task.get("props", ()):
            if p["fixed"]:
                continue
            j = m.body_jntadr[m.body(p["name"]).id]
            adr = m.jnt_qposadr[j]
            x, y, z = p["pos"]
            if "area" in p:
                c, h = p["area"]["center"], p["area"]["half"]
                x, y = c[0] + self.rng.uniform(-h[0], h[0]) * noise, c[1] + self.rng.uniform(-h[1], h[1]) * noise
                if frame:       # an area is in the task's own coordinates
                    x, y = frame.xy(x, y)
            else:
                x += self.rng.uniform(-1, 1) * p["jitter"][0] * noise
                y += self.rng.uniform(-1, 1) * p["jitter"][1] * noise
            yaw = float(p.get("yaw", 0.0)) + self.rng.uniform(-1, 1) * p["yaw_jitter"] * noise
            hz = p["half"][1] if p["kind"] == "cylinder" else p["half"][2]
            z += (self.size_scale.get(p["name"], 1.0) - 1.0) * hz       # a bigger thing still stands on what it stood on
            d.qpos[adr:adr + 3] = x, y, z
            d.qpos[adr + 3:adr + 7] = np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)
            out[p["name"]] = [float(x), float(y), float(z), float(yaw)]
        return out

    def base(self) -> tuple[np.ndarray, float]:
        return self.d.qpos[self.r.root_q:self.r.root_q + 3].copy(), self.r.yaw(self.d)

    def to_robot_frame(self, world: np.ndarray) -> np.ndarray:
        """Inverse of G1Mirror.step's place(): world to Mapper's frame, feet at the origin, pelvis at the model's 0.793, facing +x."""
        base, yaw = self.base()
        return RT.rotz(-yaw) @ (np.asarray(world) - base) + np.array([0, 0, 0.793])

    def grasp(self, side: str) -> np.ndarray:
        return self.d.site_xpos[self.hands.pinch.site[side]].copy()


class WalkerShim:
    """Where Walker sat in G1Mirror.step, for input with its own base command: a policy's. Standing, hold_at keeps it where it last stopped, as with a person.
    Retains Walker's static-collider Clearance guard so a policy never walks through stairs, walls or bed frames."""

    def __init__(self, mirror: TaskMirror):
        self.mirror = mirror
        self.clear = getattr(mirror.walker, "clear", None)
        self.keep = None
        self.cmd = np.zeros(3)
        self.walking = False
        self.anchor = None

    def forget(self):
        self.__init__(self.mirror)

    def stood_up(self, home, now):
        return tuple(home)

    def update(self, neck, low, person_yaw, heading, home, base, velocity, yaw, dt) -> np.ndarray:
        if self.anchor is None:
            self.anchor = (float(base[0]), float(base[1]), float(yaw))
        if self.keep is None and self.clear is not None:
            self.keep = self.clear.keep(base[:2])
        cmd = self.cmd.copy()
        if self.clear is not None and float(np.linalg.norm(cmd[:2])) >= 0.05:
            c, s = np.cos(yaw), np.sin(yaw)
            v_world = np.array([c * cmd[0] - s * cmd[1], s * cmd[0] + c * cmd[1]])
            step = v_world / max(float(np.linalg.norm(v_world)), 1e-6) * 0.08
            here, ahead = self.clear.at(base[:2]), self.clear.at(base[:2] + step)
            if ahead < self.keep and ahead < here:
                cmd[:2] = 0.0
        moving = float(np.linalg.norm(cmd)) >= 0.05
        if self.walking and not moving:
            self.anchor = (float(base[0]), float(base[1]), float(yaw))
        self.walking = moving
        return cmd if moving else np.zeros(3)


class PolicyInput:
    """A policy's output where Mapper's and Walker's come out, so it runs the very same G1Mirror.step as a person.

        pi = PolicyInput(mirror); pi.set(wrists, closed, crouch, cmd); mirror.step(pi.HEAD, pi.NO_HANDS)
    wrists: side -> (position, 3x3) in Mapper's frame; closed: side -> 0..1; crouch: m; cmd: vx, vy, wz."""

    HEAD = np.array([0, 1.5, 0, 0, 0, 0, 1.0])
    NO_HANDS = {"left": (None, False), "right": (None, False)}

    def __init__(self, mirror: TaskMirror):
        self.mirror = mirror
        self.wrists = {}
        self.closed = {"left": 0.0, "right": 0.0}
        self.crouch = 0.0
        self.saved = (mirror.walker, mirror.map.update)
        mirror.walker = WalkerShim(mirror)
        mirror.map.update = mirror._capture(self._update)
        mirror.map.top_z = 0.0
        mirror.map.yaw = mirror.map.yaw0 = 0.0
        self.home = {s: (np.array([0.2, (1 if s == "left" else -1) * 0.15, RT.Geometry.robot_shoulder_z - 0.2]), np.eye(3)) for s in SIDES}

    def detach(self):
        """Give the robot back to Mapper and a fresh Walker, as it now stands: a person takes over."""
        import walk as W
        m = self.mirror
        _, m.map.update = self.saved
        m.map.forget_person()
        m.walker = W.Walker(W.Clearance(m.m, m.d))
        m.r.cmd[:] = 0

    def set(self, wrists: dict, closed: dict, crouch: float, cmd):
        self.wrists, self.closed, self.crouch = wrists, closed, float(crouch)
        self.mirror.walker.cmd = np.asarray(cmd, float)

    def _update(self, head, hands, dt=0.02):
        w, R, elbow = {}, {}, {}
        forearm = self.mirror.task.get("plan", {}).get("forearm")
        for s in SIDES:
            w[s], R[s] = self.wrists.get(s, self.home[s])
            elbow[s] = None
            if forearm:     # the demonstrations of this task had a forearm (scripted.py), and an arm without one is a different arm: same relaxed elbow, from the wrist it's told
                sign = 1.0 if s == "left" else -1.0
                ik = self.mirror.ik
                e = L.natural_elbow(np.array([-0.05, sign * 0.13, 1.07]), w[s], np.array([0.0, sign, 0.0]), ik.upper, ik.fore)
                elbow[s] = w[s] + RT.unit(e - w[s]) * self.mirror.map.g.robot_forearm_m
        return RT.Targets(wrist=w, wrist_R=R, elbow=elbow, closed=dict(self.closed), tracked={s: True for s in SIDES}, crouch=max(0.0, self.crouch), curls={s: {} for s in SIDES})
