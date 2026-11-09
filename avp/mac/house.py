"""The apartment (sim/household/apartment.py) as a place to drive the G1 from the headset: pull the sheet off the bed, move the pillow,
wipe crumbs off the kitchen counter, carry laundry to the stairs. Simulation only.

The robot starts at a station and follows your arms one to one, not scaled down to its size, or a person couldn't reach its bed. Between
rooms the operator moves it; within one it walks where you walk (walk.py). It can't climb the stairs and stops short of them: its policies
were trained on flat ground. A pinch near something grips it with a constraint at the hand, which means a pinch always holds:
the fingers don't carry the load, as in the household sim's own grips. Cloth and contact are physics. A soft spring at the pelvis keeps the
robot where it stands when furniture pushes it (hold_at), which a real robot wouldn't have.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

import apartment as A
import dex5
import manip
import sim as S

# A sheet one step coarser than the household sim's: 16 x 18 took 15 of the 20 ms a tick has before the robot's own work.
# A tall bed: from a 1.04 m shoulder a 0.39 m arm can't reach forward at all at a 55 cm mattress, standing.
LAYOUT = A.Layout(sheet_count=(11, 12), basket=(2.4, 4.45), mattress_top=0.72)
ROOMS = ("bedroom", "kitchen", "living", "hall")
TOOLS = {"pillow": (0.35, 0.22, 0.06), "sponge": (0.06, 0.04, 0.02), "laundry": (0.13, 0.11, 0.045)}     # half sizes, m
GRIP_REACH = 0.11       # a hand grips what's this close to the point between its fingers: about the size of the hand
CLOTH_R = 0.2           # a pinch takes the sheet within this: the cloth's grid is 21 cm
CLOSE_AT, OPEN_AT = 0.7, 0.35                               # a little apart, so a shaky pinch doesn't let go


@dataclass(frozen=True)
class Station:
    x: float
    y: float
    yaw: float
    camera: int     # the side of the person the Mac's view looks from: a wall stands on the other
    what: str


STATIONS = {
    "bedroom": Station(1.7, 4.75, np.pi / 2, 1, "Pull the sheet off the bed, put the pillow in the basket"),
    "kitchen": Station(5.25, 6.2, np.pi / 2, 1, "Pick up the sponge, wipe the crumbs off the counter"),
    "stairs": Station(8.95, 1.6, np.pi / 2, -1, "Take the folded laundry from the side table and put it on the stairs"),
}
FIRST = "bedroom"

STEPS = 11
STEP_RISE, STEP_RUN = 0.17, 0.27
STAIR_X, STAIR_Y = (8.4, 9.5), 2.0


def _stairs(spec: mujoco.MjSpec):
    """Everything here collides: a visual-only geom on the world body would hide every wall from the page (stream._visible)."""
    wb = spec.worldbody
    box = mujoco.mjtGeom.mjGEOM_BOX
    x0, x1 = STAIR_X
    cx, hx = (x0 + x1) / 2, (x1 - x0) / 2
    for i in range(STEPS):
        h = STEP_RISE * (i + 1)
        wb.add_geom(name=f"stair_{i}", type=box, material="wood", size=[hx, STEP_RUN / 2, h / 2],
                    pos=[cx, STAIR_Y + STEP_RUN * (i + 0.5), h / 2])
    top = STEP_RISE * STEPS
    length = STEP_RUN * STEPS
    wb.add_geom(name="landing", type=box, material="wood", size=[hx, 0.45, top / 2], pos=[cx, STAIR_Y + length + 0.45, top / 2])
    # a banister on the open side: posts and a rail that climbs with the stairs
    for i in range(0, STEPS, 2):
        h = STEP_RISE * (i + 1)
        wb.add_geom(name=f"post_{i}", type=mujoco.mjtGeom.mjGEOM_CYLINDER, material="wood_dark", size=[0.02, 0.45, 0],
                    pos=[x0 + 0.03, STAIR_Y + STEP_RUN * (i + 0.5), h + 0.45])
    p0 = np.array([x0 + 0.03, STAIR_Y + STEP_RUN * 0.5, STEP_RISE + 0.9])
    p1 = np.array([x0 + 0.03, STAIR_Y + STEP_RUN * (STEPS - 0.5), top + 0.9])
    wb.add_geom(name="rail", type=mujoco.mjtGeom.mjGEOM_CAPSULE, material="wood_dark", fromto=[*p0, *p1], size=[0.025, 0, 0])
    # the side table at the foot of the stairs, and the folded laundry on it
    tx, ty, top_t = 9.3, 1.8, 0.85
    wb.add_geom(name="stair_table", type=box, material="wood", size=[0.18, 0.18, top_t / 2], pos=[tx, ty, top_t / 2])
    laundry = wb.add_body(name="laundry", pos=[tx - 0.08, ty + 0.05, top_t + 0.05])
    laundry.add_freejoint()
    laundry.add_geom(name="laundry", type=box, size=[0.13, 0.11, 0.045], rgba=[0.93, 0.93, 0.97, 1], mass=0.5, friction=[1.0, 0.01, 0.001])


def build_spec(g1: mujoco.MjSpec, furnish: bool = True) -> mujoco.MjSpec:
    """The apartment with the stairs, a pillow within reach of the foot of the bed, and the G1 in it. furnish=False: the physics a
    browser runs: 350 MB less, the furniture's meshes and textures, drawn from the full model's scene instead."""
    spec = A.build(LAYOUT, sheet=True, dirt=True, rooms=ROOMS, furnish=furnish)
    spec.body("pillow").pos = [LAYOUT.bed_center[0] + 0.45, 5.02, LAYOUT.mattress_top + 0.08]
    spec.body("sponge").pos[0] -= 0.15     # relative to its frame
    spec.body("sponge").pos[1] -= 0.07
    for b in spec.bodies:
        if b.name.startswith("crumb"):
            b.pos[1] -= 0.1     # within a G1's reach of the counter's edge
    _stairs(spec)
    S._freeze_props(spec, keep=("pillow", "sponge", "laundry", "crumb", "dirt"))
    manip.add_grasp_sites(g1)
    if any(b.name == "left_hand_index_0_link" for b in g1.bodies) and any(j.name == "left_hand_little_0_joint" for j in g1.joints):
        for side in ("left", "right"):
            g1.site(f"{side}_grasp").pos = dex5.GRASP[side]
    spec.worldbody.add_frame().attach_body(g1.body("pelvis"), "", "")
    n = sum(1 for b in spec.bodies if b.name.startswith("sheet_") and b.name[6:].isdigit())
    manip.add_pinch_constraints(spec, "sheet", n)
    for tool in TOOLS:
        for side in ("left", "right"):
            manip.add_tool_weld(spec, tool, side)
    S._arms_through_cloth(spec, "g1")
    return spec


HOLD_N_PER_M, HOLD_MAX_N = 300.0, 60.0
HOLD_NM_PER_RAD, HOLD_MAX_NM = 60.0, 20.0


def hold_at(d, body: int, base: np.ndarray, yaw: float, home: tuple):
    """A soft spring from the pelvis to home, where it stands. Without it the counter shoved the robot 12 cm back at 25 degrees of tilt, out of reach."""
    pull = HOLD_N_PER_M * (np.array(home[:2]) - base[:2])
    turn = (home[2] - yaw + np.pi) % (2 * np.pi) - np.pi
    d.xfrc_applied[body, :2] = np.clip(pull, -HOLD_MAX_N, HOLD_MAX_N)
    d.xfrc_applied[body, 5] = np.clip(HOLD_NM_PER_RAD * turn, -HOLD_MAX_NM, HOLD_MAX_NM)


class Hands:
    """A pinch grips what's near the hand and letting go drops it. Closed is what the person's fingers say, 0 to 1."""

    def __init__(self, m: mujoco.MjModel):
        self.m = m
        self.pinch = manip.Pinch(m, ["sheet"])
        self.tool = {t: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, t) for t in TOOLS}
        self.holding: dict[str, str | None] = {"left": None, "right": None}

    def forget(self):
        """After a reset: the data the grips were in has gone."""
        self.pinch.held = {"left": [], "right": []}
        self.holding = {"left": None, "right": None}

    def _grip(self, d, side: str) -> str | None:
        at = d.site_xpos[self.pinch.site[side]]
        taken = set(self.holding.values())
        gaps = []
        for t, b in self.tool.items():
            if t not in taken:      # from the hand to the object's surface, in the object's own axes
                inside = d.xmat[b].reshape(3, 3).T @ (at - d.xpos[b])
                gaps.append((float(np.linalg.norm(np.maximum(np.abs(inside) - TOOLS[t], 0.0))), t))
        gap, tool = min(gaps)
        if gap < GRIP_REACH:
            manip.grip_tool(self.m, d, tool, side)
            return tool
        return "sheet" if self.pinch.close(d, side, cloths=["sheet"], radius=CLOTH_R) else None

    def update(self, d, closed: dict):
        for side, held in self.holding.items():
            if held is None and closed[side] > CLOSE_AT:
                self.holding[side] = self._grip(d, side) or "nothing"
            elif held is not None and closed[side] < OPEN_AT:
                if held == "sheet":
                    self.pinch.open(d, side)
                elif held != "nothing":
                    manip.grip_tool(self.m, d, held, side, on=False)
                self.holding[side] = None
