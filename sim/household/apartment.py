"""A small apartment for the household simulation: bedroom with a double bed, a doorway, a kitchen counter with a sink.

Plan (metres, x east, y north, floor at z = 0):

    y=5.4 +---------------------------+---------------------------+
          |  [table]  headboard       |      kitchen counter      |
          |          +--------+       |  ====[sink]=========      |
          |          |  bed   |       |                           |
          |          | 1.6 x 2|       |                           |
          |          +--------+       |      (floor dirt)         |
          |                  [basket] |                           |
          |                           door                        |
          |   (robot start)           |                           |
    y=0   +---------------------------+---------------------------+
         x=0                        x=4.0                       x=8.0

The bed's mattress top is at 0.55 m, as on a real double bed. The sheet is MuJoCo cloth (flexcomp); the duvet and the
pillow start as rigid props. Furniture is plain boxes; NVIDIA SimReady's CC-BY-4.0 props can replace them later
(docs/humanoid-sim-resources.md).
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

WALL_H = 2.4
WALL_T = 0.1


@dataclass(frozen=True)
class Layout:
    room: tuple = (8.0, 5.4)
    divider_x: float = 4.0
    door_y: tuple = (0.8, 1.8)
    bed_center: tuple = (2.0, 4.35)    # mattress centre; headboard on the north wall
    bed_size: tuple = (1.6, 2.0)       # x (width), y (length)
    mattress_top: float = 0.55
    basket: tuple = (3.4, 2.7)
    counter: tuple = (6.0, 5.05)       # centre; 2.4 x 0.6, top at 0.9 m
    counter_size: tuple = (2.4, 0.6)
    counter_top: float = 0.9
    sheet_count: tuple = (16, 18)      # cloth vertices along x, y: 14 cm grid (docs/household-sim.md: speed vs size)
    sheet_size: tuple = (2.1, 2.3)     # flat sheet: hangs ~0.25 m over the sides and foot, clear of the headboard


L = Layout()


def _mat(spec, name, rgba):
    spec.add_material(name=name, rgba=rgba)


def build(layout: Layout = L, sheet: bool = True, dirt: bool = True, timestep: float = 0.004) -> mujoco.MjSpec:
    s = mujoco.MjSpec()
    s.option.timestep = timestep
    # Measured on an M1 Max (docs/household-sim.md): cloth with bending stiffness needs the discrete integrator and
    # ran at 0.04x real time for a bed sheet; limp cloth (edge constraints only) with the sparse CG solver runs 3-20x
    # faster. Bed sheets are limp, so this is the default.
    s.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    s.option.solver = mujoco.mjtSolver.mjSOL_CG
    s.option.jacobian = mujoco.mjtJacobian.mjJAC_SPARSE
    s.option.iterations = 30
    s.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    s.visual.global_.offwidth = 1920
    s.visual.global_.offheight = 1080
    s.visual.quality.shadowsize = 4096
    s.visual.headlight.ambient = [0.35, 0.35, 0.35]
    s.visual.headlight.diffuse = [0.55, 0.55, 0.55]
    s.add_texture(name="floor", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                  rgb1=[0.62, 0.5, 0.38], rgb2=[0.58, 0.46, 0.35], width=512, height=512)
    s.add_material(name="floor", textures=["", "floor"], texrepeat=[8, 8], texuniform=True)
    for name, rgba in [("wall", [0.92, 0.91, 0.88, 1]), ("wood", [0.55, 0.38, 0.24, 1]),
                       ("mattress", [0.93, 0.93, 0.9, 1]), ("frame", [0.35, 0.26, 0.2, 1]),
                       ("counter", [0.85, 0.85, 0.82, 1]), ("steel", [0.7, 0.72, 0.75, 1]),
                       ("basket", [0.75, 0.6, 0.4, 1]), ("pillow", [0.95, 0.95, 0.98, 1]),
                       ("duvet", [0.55, 0.68, 0.85, 1]), ("dirt", [0.25, 0.2, 0.12, 1])]:
        _mat(s, name, rgba)
    wb = s.worldbody
    W, H = layout.room
    wb.add_light(pos=[W / 2, H / 2, 3.2], dir=[0, 0, -1], diffuse=[0.7, 0.7, 0.7],
                 castshadow=True, attenuation=[1, 0, 0])
    wb.add_light(pos=[1.5, 1.0, 2.3], dir=[0.3, 0.5, -1], diffuse=[0.35, 0.35, 0.35], castshadow=False)
    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], material="floor",
                pos=[W / 2, H / 2, 0])

    def box(name, center, half, material, body=None, **kw):
        (body or wb).add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=list(center), size=list(half),
                              material=material, **kw)

    # outer walls (south wall low so the camera sees in)
    box("wall_n", (W / 2, H + WALL_T / 2, WALL_H / 2), (W / 2, WALL_T / 2, WALL_H / 2), "wall")
    box("wall_w", (-WALL_T / 2, H / 2, WALL_H / 2), (WALL_T / 2, H / 2, WALL_H / 2), "wall")
    box("wall_e", (W + WALL_T / 2, H / 2, WALL_H / 2), (WALL_T / 2, H / 2, WALL_H / 2), "wall")
    box("wall_s", (W / 2, -WALL_T / 2, 0.15), (W / 2, WALL_T / 2, 0.15), "wall")
    # divider with a doorway
    x = layout.divider_x
    d0, d1 = layout.door_y
    box("div_s", (x, d0 / 2, WALL_H / 2), (WALL_T / 2, d0 / 2, WALL_H / 2), "wall")
    box("div_n", (x, (d1 + H) / 2, WALL_H / 2), (WALL_T / 2, (H - d1) / 2, WALL_H / 2), "wall")
    box("div_top", (x, (d0 + d1) / 2, 2.2), (WALL_T / 2, (d1 - d0) / 2, 0.2), "wall")

    # bed: frame, mattress, headboard; the mattress is soft-ish (solref) like a real one
    cx, cy = layout.bed_center
    bw, bl = layout.bed_size
    top = layout.mattress_top
    bed = wb.add_body(name="bed", pos=[cx, cy, 0])
    box("bed_frame", (0, 0, 0.15), (bw / 2 + 0.04, bl / 2 + 0.04, 0.15), "frame", bed)
    box("mattress", (0, 0, (top + 0.3) / 2), (bw / 2, bl / 2, (top - 0.3) / 2), "mattress", bed,
        solref=[0.02, 0.8], friction=[0.9, 0.01, 0.001])
    box("headboard", (0, bl / 2 + 0.06, 0.55), (bw / 2 + 0.06, 0.03, 0.55), "frame", bed)
    # bedside table
    box("bedside", (cx - bw / 2 - 0.35, cy + bl / 2 - 0.25, 0.25), (0.22, 0.2, 0.25), "wood")
    # laundry basket: an open box the robot drops the old sheet into
    bx, by = layout.basket
    bk = wb.add_body(name="basket", pos=[bx, by, 0])
    for nm, c, h in [("bk_floor", (0, 0, 0.01), (0.25, 0.18, 0.01)),
                     ("bk_w", (-0.24, 0, 0.17), (0.01, 0.18, 0.17)), ("bk_e", (0.24, 0, 0.17), (0.01, 0.18, 0.17)),
                     ("bk_s", (0, -0.17, 0.17), (0.25, 0.01, 0.17)), ("bk_n", (0, 0.17, 0.17), (0.25, 0.01, 0.17))]:
        box(nm, c, h, "basket", bk)

    # pillow and folded duvet (rigid for now: step 10 of docs/household-sim.md)
    pil = wb.add_body(name="pillow", pos=[cx, cy + bl / 2 - 0.3, top + 0.08])
    pil.add_freejoint()
    box("pillow", (0, 0, 0), (0.35, 0.22, 0.06), "pillow", pil, mass=0.6, friction=[1.0, 0.01, 0.001])

    # kitchen counter with a sink basin
    kx, ky = layout.counter
    kw, kd = layout.counter_size
    kt = layout.counter_top
    box("counter_l", (kx - kw / 4 - 0.15, ky, kt / 2), (kw / 4 - 0.15, kd / 2, kt / 2), "counter")
    box("counter_r", (kx + kw / 4 + 0.15, ky, kt / 2), (kw / 4 - 0.15, kd / 2, kt / 2), "counter")
    box("sink_floor", (kx, ky, kt - 0.2), (0.3, kd / 2, 0.01), "steel")
    box("sink_base", (kx, ky, (kt - 0.21) / 2), (0.3, kd / 2, (kt - 0.21) / 2), "counter")
    box("sink_front", (kx, ky - kd / 2 + 0.01, kt - 0.1), (0.3, 0.01, 0.1), "steel")

    # a kitchen sponge by the sink, for wiping the counter
    sp = wb.add_body(name="sponge", pos=[kx - 0.42, ky - 0.12, kt + 0.021])
    sp.add_freejoint()
    sp.add_geom(name="sponge", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.06, 0.04, 0.02], rgba=[0.95, 0.8, 0.2, 1],
                mass=0.04, friction=[1.2, 0.01, 0.001])

    if dirt:
        rng = np.random.default_rng(3)
        # crumbs on the counter (left part) and dirt on the kitchen floor: small loose discs the robot wipes off
        for i in range(12):
            p = [kx - kw / 2 + 0.15 + rng.uniform(0, 0.6), ky + rng.uniform(-0.2, 0.15), kt + 0.006]
            b = wb.add_body(name=f"crumb{i}", pos=p)
            b.add_freejoint()
            b.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.012, 0.005, 0], material="dirt", mass=0.002)
        for i in range(20):
            p = [rng.uniform(4.8, 7.4), rng.uniform(0.6, 3.0), 0.004]
            b = wb.add_body(name=f"dirt{i}", pos=p)
            b.add_freejoint()
            b.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.015, 0.003, 0], material="dirt", mass=0.002)

    if sheet:
        s = with_cloth(s, [sheet_xml(layout)])
    return s


def with_cloth(s: mujoco.MjSpec, flexcomps: list[str]) -> mujoco.MjSpec:
    """flexcomp is an MJCF macro with no MjSpec builder: write the spec out, add the cloth, read it back."""
    xml = s.to_xml()
    i = xml.rindex("</worldbody>")
    return mujoco.MjSpec.from_string(xml[:i] + "\n".join(flexcomps) + xml[i:])


def sheet_xml(layout: Layout = L, name: str = "sheet", z_extra: float = 0.0, rgba=(0.97, 0.97, 1.0, 1.0)) -> str:
    """A flat sheet as MuJoCo cloth, laid flat just above the mattress; it drapes over the sides when it settles."""
    nx, ny = layout.sheet_count
    sx, sy = layout.sheet_size
    cx, cy = layout.bed_center
    return f"""<flexcomp name="{name}" type="grid" dim="2" count="{nx} {ny} 1"
  spacing="{sx / (nx - 1):.4f} {sy / (ny - 1):.4f} 0.05" pos="{cx} {cy - 0.2} {layout.mattress_top + 0.02 + z_extra}"
  radius="0.008" mass="0.55" rgba="{' '.join(str(v) for v in rgba)}">
 <contact condim="3" solref="0.01 1" selfcollide="none" friction="0.9 0.01 0.001"/>
 <edge equality="true" damping="0.02"/>
</flexcomp>"""
