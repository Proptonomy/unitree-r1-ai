"""The apartment for the household simulation: one bedroom, one bathroom, an entrance hall, an open kitchen with a
dining area, and a living room, furnished with NVIDIA SimReady models (simready.py, all CC-BY-4.0).

Plan (metres, x east, y north, floor at z = 0; walls 2.4 m, the web app cuts them down to see in):

    y=7.0 +--------------------------------+----------------------------------------------------+
          | [tbl]   headboard   [tbl]      | wall cab.  [sink]   [hob]  [range] [fridge] |
          |        +-----------+           | ===counter==========================        |
          |        |    bed    |   chest   |                                             |
          | bench  | 1.6 x 2.0 |           |        chair chair chair                    |
          |        +-----------+           |        [ dining table ]                     |
          |                                |        chair chair chair                    |
          |                       basket   |                                             |
    y=2.2 +----------------------+  door +-+               [   TV   ]                    |
          | vanity    |  door   |  hall  open           [coffee table]                 |
          | toilet  bathroom    |  start                                                |
          | washbasin  [washer] |        |               [    sofa    ]                  |
    y=0   +---------------------+--------+---------------------------------------------+
         x=0                  x=2.6    x=4.0                                                 x=9.6

What the robots handle is physics, not props: the bed's sheet is MuJoCo cloth, the sponge and the crumbs are free
bodies, the counter it wipes and the mattress are plain boxes with known friction. SimReady has no domestic bed,
dining table or textiles (simready_catalog.json): those are boxes and cloth. Appliances and furniture are fixed;
small items (kettle, mugs, plates, chairs) are free bodies where the catalog marks them dynamic.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

WALL_H = 2.4
WALL_T = 0.1


@dataclass(frozen=True)
class Layout:
    room: tuple = (9.6, 7.0)
    bath_x: float = 2.6                # bathroom | hall wall
    bed_wall_y: float = 2.2            # bathroom + hall | bedroom wall
    living_x: float = 4.0              # bedroom + hall | kitchen + living wall
    bath_door_y: tuple = (1.3, 2.1)    # on x = bath_x
    bed_door_x: tuple = (2.85, 3.75)   # on y = bed_wall_y
    hall_open_y: tuple = (0.3, 1.9)    # on x = living_x
    start: tuple = (3.3, 0.9, np.pi / 2)   # in the hall, facing north
    bed_center: tuple = (1.7, 5.88)    # mattress centre; headboard on the north wall
    bed_size: tuple = (1.6, 2.0)       # x (width), y (length)
    mattress_top: float = 0.55
    bed_frame_inset: float = -0.04     # m the bed frame sits in from the mattress's sides (< 0: proud of it, the old
                                       # bed; > 0: tucked under, room for a crouching robot's knees)
    basket: tuple = (2.55, 2.65)       # inside the bedroom, beside the door
    counter: tuple = (5.9, 6.7)        # sink centre; the wiped counter is left of it (x from counter[0] - 1.1)
    counter_size: tuple = (2.2, 0.6)   # the run the wiping uses: left part, sink, right part
    counter_top: float = 0.9
    sheet_count: tuple = (16, 18)      # cloth vertices along x, y: 14 cm grid (docs/household-sim.md: speed vs size)
    sheet_size: tuple = (2.1, 2.3)     # flat sheet: hangs ~0.25 m over the sides and foot, clear of the headboard
    route_bed: tuple = ((3.3, 1.7), (3.3, 2.75))        # hall -> through the bedroom door
    route_kitchen: tuple = ((3.3, 1.1), (4.7, 1.1))     # hall -> living room


L = Layout()

# Which way each SimReady model's front points before any rotation, in degrees (0 = +x, -90 = -y, 180 = -x),
# checked by rendering every model from four sides (2026-11-02): the LG appliances, the sofa, the TV and the bedside
# table face +x; most others -y; the faucet's spout -x. Items not listed are symmetric enough not to matter.
FRONT = {
    "fridge": 0, "stove": 0, "dishwasher": 0, "laundry_wm4000hwa": 0, "couch": 0, "tv": 0, "bedside_table": 0,
    "microwave": -90, "stovetop": -90, "toaster": -90, "kettle": -90, "air_fryer": -90, "pedal_trash_can": -90,
    "dining_chair": -90, "chest_of_drawers": -90, "toilet": -90, "vanity_sink_faucet": -90, "washbasin": -90,
    "towel_rail": -90, "faucet": 180, "coffee_table": 0,
}
N, S_, E, W_ = 90, -90, 0, 180   # the direction an item's front should face in the room
# (catalog item, x, y, facing, z): z None = stood on the surface below it (SURFACE_Z)
FURNITURE = [
    # bedroom: bedside tables against the headboard wall facing the room, the chest of drawers on the east wall
    ("bedside_table", 0.5, 6.74, S_, 0), ("bedside_table", 2.9, 6.74, S_, 0),
    ("bedside_lamp", 0.5, 6.74, S_, None), ("chest_of_drawers", 3.68, 5.6, W_, 0),
    ("towel", 3.86, 4.85, W_, 1.1), ("towel", 3.86, 5.05, W_, 1.1),
    # bathroom
    ("toilet", 0.4, 1.6, E, 0), ("vanity_sink_faucet", 1.55, 1.9, S_, 0), ("washbasin", 0.75, 0.33, N, 0.4),
    ("laundry_wm4000hwa", 1.9, 0.45, N, 0), ("cleaning_soap_dispenser", 1.75, 0.3, S_, 1.3),
    ("towel_rail", 0.06, 0.9, E, 1.0),
    # kitchen: worktop on the north wall (boxes in build(): dishwasher end, the wiped part, sink, right part),
    # then the LG range and fridge; everything faces into the room (south)
    ("dishwasher", 4.45, 6.56, S_, 0), ("air_fryer", 4.42, 6.72, S_, 1.25),
    ("faucet", 5.9, 6.88, S_, 0.9), ("dish_drying_set", 6.42, 6.78, S_, None),
    ("cleaning_dishsoap", 5.5, 6.9, S_, None), ("cleaning_cloth", 6.3, 6.43, S_, None),
    ("stovetop", 6.98, 6.63, S_, 0.9 - 0.06), ("kettle", 7.48, 6.5, S_, None),
    ("toaster", 7.48, 6.86, S_, None),
    ("stove", 8.12, 6.52, S_, 0), ("cookware_set", 6.98, 6.6, S_, 1.0), ("fridge", 9.05, 6.5, S_, 0),
    ("microfiber_towel", 5.1, 6.9, S_, None), ("pedal_trash_can", 4.3, 5.7, E, 0),
    # dining: chairs face the table
    ("dining_chair", 6.2, 4.05, N, 0), ("dining_chair", 6.8, 4.05, N, 0), ("dining_chair", 7.4, 4.05, N, 0),
    ("dining_chair", 6.2, 5.55, S_, 0), ("dining_chair", 6.8, 5.55, S_, 0), ("dining_chair", 7.4, 5.55, S_, 0),
    ("plates", 6.2, 4.6, N, 0.76), ("plates", 6.8, 4.6, N, 0.76), ("plates", 7.4, 4.6, N, 0.76),
    ("mugs", 6.5, 4.85, N, 0.76), ("glasses", 7.1, 4.85, N, 0.76), ("cutlery_set", 6.8, 5.0, N, 0.76),
    # living room: the sofa on the south wall faces the TV, the TV faces the sofa, the coffee table between
    ("couch", 6.8, 0.45, N, 0), ("coffee_table", 6.8, 1.55, N, 0), ("tv", 6.8, 3.12, S_, 0.45),
]
# boxes for what SimReady has no model of, or a model that is not converted: (name, centre, half size, material)
BOXES = [
    ("bed_bench", (3.72, 4.0, 0.22), (0.22, 0.6, 0.22), "wood"),
    ("duvet_folded_1", (3.72, 3.75, 0.49), (0.2, 0.28, 0.05), "duvet"),
    ("duvet_folded_2", (3.72, 4.3, 0.49), (0.2, 0.28, 0.05), "duvet"),
    ("linen_folded", (3.62, 5.95, 1.04), (0.15, 0.18, 0.04), "pillow"),
    ("dining_table_top", (6.8, 4.8, 0.735), (0.9, 0.45, 0.025), "wood"),
    ("dining_table_legs", (6.8, 4.8, 0.36), (0.8, 0.35, 0.35), "wood_dark"),
    ("tv_bench", (6.8, 3.12, 0.22), (0.8, 0.2, 0.22), "wood_dark"),
    ("couch_pillow_1", (6.3, 0.55, 0.62), (0.2, 0.08, 0.18), "cushion"),
    ("couch_pillow_2", (7.3, 0.55, 0.62), (0.2, 0.08, 0.18), "cushion"),
]
FALLBACK = {   # half sizes for items whose model is missing, so the room still has the furniture's footprint
    "couch": (1.0, 0.45, 0.4), "fridge": (0.45, 0.4, 0.9), "stove": (0.38, 0.33, 0.46), "dishwasher": (0.3, 0.3, 0.43),
    "chest_of_drawers": (0.4, 0.25, 0.5), "toilet": (0.2, 0.33, 0.38), "laundry_wm4000hwa": (0.39, 0.35, 0.5),
    "vanity_sink_faucet": (0.4, 0.25, 0.43), "coffee_table": (0.5, 0.3, 0.2), "tv": (0.86, 0.04, 0.5),
    "bedside_table": (0.23, 0.2, 0.3), "dining_chair": (0.22, 0.22, 0.45),
}


def _mat(spec, name, rgba):
    spec.add_material(name=name, rgba=rgba)


def _simready_ok() -> bool:
    try:
        import simready  # noqa: F401
        return True
    except ImportError:
        return False


def build(layout: Layout = L, sheet: bool = True, dirt: bool = True, timestep: float = 0.004,
          furnish: bool = True, linen: tuple = (), rooms: tuple | None = None) -> mujoco.MjSpec:
    """rooms: furnish only these rooms (bedroom, bathroom, kitchen, living, hall); None = all. A bed task needs the
    bedroom only: the other rooms' SimReady models were most of the compile time (57 s on the PC), memory and the
    6 MB scene sent to the browser. Walls and floors are always built."""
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
                       ("wood_dark", [0.32, 0.24, 0.18, 1]), ("tile", [0.86, 0.88, 0.9, 1]),
                       ("mattress", [0.93, 0.93, 0.9, 1]), ("frame", [0.35, 0.26, 0.2, 1]),
                       ("counter", [0.85, 0.85, 0.82, 1]), ("cabinet", [0.95, 0.95, 0.93, 1]),
                       ("steel", [0.7, 0.72, 0.75, 1]), ("basket", [0.75, 0.6, 0.4, 1]),
                       ("pillow", [0.95, 0.95, 0.98, 1]), ("duvet", [0.55, 0.68, 0.85, 1]),
                       ("cushion", [0.75, 0.55, 0.4, 1]), ("dirt", [0.25, 0.2, 0.12, 1])]:
        _mat(s, name, rgba)
    wb = s.worldbody
    W, H = layout.room
    wb.add_light(pos=[W / 2, H / 2, 3.2], dir=[0, 0, -1], diffuse=[0.7, 0.7, 0.7], castshadow=True,
                 attenuation=[1, 0, 0])
    wb.add_light(pos=[1.5, 1.0, 2.3], dir=[0.3, 0.5, -1], diffuse=[0.35, 0.35, 0.35], castshadow=False)
    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], material="floor",
                pos=[W / 2, H / 2, 0])
    wb.add_geom(name="bath_floor", type=mujoco.mjtGeom.mjGEOM_BOX, size=[layout.bath_x / 2, layout.bed_wall_y / 2, 0.002],
                pos=[layout.bath_x / 2, layout.bed_wall_y / 2, 0.002], material="tile")

    def box(name, center, half, material, body=None, **kw):
        (body or wb).add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=list(center), size=list(half),
                              material=material, **kw)

    def wall_x(name, x, y0, y1, gaps=()):
        """A wall along y at x, with door gaps (y_a, y_b) and a lintel over each."""
        cuts = [y0] + [v for g in gaps for v in g] + [y1]
        for i in range(0, len(cuts), 2):
            a, b = cuts[i], cuts[i + 1]
            if b - a > 1e-3:
                box(f"{name}_{i}", (x, (a + b) / 2, WALL_H / 2), (WALL_T / 2, (b - a) / 2, WALL_H / 2), "wall")
        for k, (a, b) in enumerate(gaps):
            box(f"{name}_lintel{k}", (x, (a + b) / 2, 2.2), (WALL_T / 2, (b - a) / 2, 0.2), "wall")

    def wall_y(name, y, x0, x1, gaps=()):
        cuts = [x0] + [v for g in gaps for v in g] + [x1]
        for i in range(0, len(cuts), 2):
            a, b = cuts[i], cuts[i + 1]
            if b - a > 1e-3:
                box(f"{name}_{i}", ((a + b) / 2, y, WALL_H / 2), ((b - a) / 2, WALL_T / 2, WALL_H / 2), "wall")
        for k, (a, b) in enumerate(gaps):
            box(f"{name}_lintel{k}", ((a + b) / 2, y, 2.2), ((b - a) / 2, WALL_T / 2, 0.2), "wall")

    t = WALL_T / 2
    wall_y("wall_n", H + t, -WALL_T, W + WALL_T)
    wall_y("wall_s", -t, -WALL_T, W + WALL_T)
    wall_x("wall_w", -t, 0, H)
    wall_x("wall_e", W + t, 0, H)
    wall_x("wall_bath", layout.bath_x, 0, layout.bed_wall_y, gaps=[layout.bath_door_y])
    wall_y("wall_bed_s", layout.bed_wall_y, 0, layout.living_x, gaps=[layout.bed_door_x])
    wall_x("wall_bed_e", layout.living_x, layout.bed_wall_y, H)
    wall_x("wall_hall_e", layout.living_x, 0, layout.bed_wall_y, gaps=[layout.hall_open_y])

    # bed: frame, mattress, headboard; the mattress is soft-ish (solref) like a real one
    cx, cy = layout.bed_center
    bw, bl = layout.bed_size
    top = layout.mattress_top
    bed = wb.add_body(name="bed", pos=[cx, cy, 0])
    fi = layout.bed_frame_inset
    box("bed_frame", (0, 0, 0.15), (bw / 2 - fi, bl / 2 - fi, 0.15), "frame", bed)
    # priority 2: the mattress's friction is the one used for anything on it (a cover's low 0.35, bags.py, is for
    # cover on duvet; on the mattress it let the covers slide off the bed with their duvets: measured 0.7 m)
    box("mattress", (0, 0, (top + 0.3) / 2), (bw / 2, bl / 2, (top - 0.3) / 2), "mattress", bed,
        solref=[0.02, 0.8], friction=[0.9, 0.01, 0.001], priority=2)
    box("headboard", (0, bl / 2 + 0.06, 0.55), (bw / 2 + 0.06, 0.03, 0.55), "frame", bed)
    # laundry basket: an open box the robot drops the old sheet into
    bx, by = layout.basket
    bk = wb.add_body(name="basket", pos=[bx, by, 0])
    for nm, c, h in [("bk_floor", (0, 0, 0.01), (0.25, 0.18, 0.01)),
                     ("bk_w", (-0.24, 0, 0.17), (0.01, 0.18, 0.17)), ("bk_e", (0.24, 0, 0.17), (0.01, 0.18, 0.17)),
                     ("bk_s", (0, -0.17, 0.17), (0.25, 0.01, 0.17)), ("bk_n", (0, 0.17, 0.17), (0.25, 0.01, 0.17))]:
        box(nm, c, h, "basket", bk)
    # pillow on the bed, on top of the sheet (rigid); with linen, the pillows are linen.py's (in their cases)
    if not linen:
        pil = wb.add_body(name="pillow", pos=[cx, cy + bl / 2 - 0.3, top + 0.08])
        pil.add_freejoint()
        box("pillow", (0, 0, 0), (0.35, 0.22, 0.06), "pillow", pil, mass=0.6, friction=[1.0, 0.01, 0.001])
    import linen as LN
    flex = []
    if "case" in linen:
        yw = float(getattr(LN, "PILLOW_YAW", 0.0))
        # a case lying apart turns with the pillow, or stays square to the bed (LN.CASE_TURNS False)
        cyw = yw if getattr(LN, "CASE_TURNS", True) else 0.0
        cy_, sy_ = np.cos(cyw), np.sin(cyw)
        rot = lambda dx, dy: (cy_ * dx - sy_ * dy, sy_ * dx + cy_ * dy)     # an offset turned with the pillow
        for k, c in enumerate(LN.case_places(layout)):
            LN.add_pillow(s, LN.S, f"pillow{k + 1}", c, yaw=yw)
            # the case over its pillow, or lying flat beside it (LN.CASE_APART: a fresh case next to a bare pillow)
            if LN.CASE_APART is None:
                cc = c
            else:
                ox, oy = rot(*LN.CASE_APART)
                cc = (c[0] + ox, c[1] + oy, c[2] - 0.06)
            flex.append(LN.case_xml(LN.S, f"case{k + 1}", cc, yaw=yw if LN.CASE_APART is None else cyw))
            if LN.EXTRA_CASE is not None and k == 0:     # the swap: a clean case lying flat beyond the cased pillow
                ex = LN.EXTRA_CASE
                ox, oy = rot(ex[0], ex[1])
                flex.append(LN.case_xml(LN.S, "case2", (c[0] + ox, c[1] + oy, c[2] - 0.06),
                                        yaw=(ex[2] if len(ex) > 2 else 0.0) + cyw))
    if "cover" in linen:
        for k, c in zip(LN.DUVETS, LN.cover_places(layout)):
            flex += [LN.duvet_xml(LN.S, c, f"duvet{k}"), LN.cover_xml(LN.S, c, name=f"cover{k}")]

    # kitchen worktop on the north wall: cabinets and a worktop around the sink, the dishwasher under its left end
    kx, ky = layout.counter
    kw, kd = layout.counter_size
    kt = layout.counter_top
    left0, sink0, sink1, right1 = kx - kw / 2, kx - 0.3, kx + 0.3, kx + kw / 2 + 0.68
    ext0 = layout.living_x + WALL_T / 2       # worktop over the dishwasher, left of the wiped part
    box("counter_ext", ((ext0 + left0) / 2, ky, kt - 0.02), ((left0 - ext0) / 2, kd / 2, 0.02), "counter")
    box("counter_l", ((left0 + sink0) / 2, ky, kt - 0.02), ((sink0 - left0) / 2, kd / 2, 0.02), "counter")
    box("counter_r", ((sink1 + right1) / 2, ky, kt - 0.02), ((right1 - sink1) / 2, kd / 2, 0.02), "counter")
    box("cab_l", ((left0 + sink0) / 2, ky, (kt - 0.04) / 2), ((sink0 - left0) / 2, kd / 2 - 0.02, (kt - 0.04) / 2),
        "cabinet")
    box("cab_r", ((sink1 + right1) / 2, ky, (kt - 0.04) / 2), ((right1 - sink1) / 2, kd / 2 - 0.02, (kt - 0.04) / 2),
        "cabinet")
    box("sink_base", (kx, ky, (kt - 0.25) / 2), (0.3, kd / 2 - 0.02, (kt - 0.25) / 2), "cabinet")
    box("sink_floor", (kx, ky, kt - 0.24), (0.3, kd / 2, 0.01), "steel")
    box("sink_front", (kx, ky - kd / 2 + 0.01, kt - 0.12), (0.3, 0.01, 0.12), "steel")
    box("sink_back", (kx, ky + kd / 2 - 0.01, kt - 0.12), (0.3, 0.01, 0.12), "steel")
    for nm, c, h, mat in BOXES:
        box(nm, c, h, mat)

    # the sponge the robot wipes with: SimReady's when converted, a box otherwise; a site marks where it is held
    sponge_at = [kx - 0.42, ky - 0.15, kt]
    placed = furnish and (rooms is None or "kitchen" in rooms) and _simready_ok() and _attach_item(s, "cleaning_sponge", sponge_at[0], sponge_at[1], 0, kt,
                                                         name="sponge")
    if placed:
        sx, sy, h = (float(v) for v in placed["bbox_m"])
        b = s.body("sponge")
        b.add_site(name="sponge_hold", pos=[0, 0, h], size=[0.005, 0, 0])
        # a wet kitchen sponge, 60 g: at SimReady's 20 g on a ball-joint hold the 4 ms step went unstable (measured)
        m_ = 0.06
        b.explicitinertial = True
        b.mass = m_
        b.ipos = [0, 0, h / 2]
        b.inertia = [m_ / 12 * (sy * sy + h * h), m_ / 12 * (sx * sx + h * h), m_ / 12 * (sx * sx + sy * sy)]
    else:
        sp = wb.add_body(name="sponge", pos=[sponge_at[0], sponge_at[1], kt + 0.02])
        sp.add_freejoint()
        sp.add_geom(name="sponge", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.06, 0.04, 0.02], rgba=[0.95, 0.8, 0.2, 1],
                    mass=0.04, friction=[1.2, 0.01, 0.001])
        sp.add_site(name="sponge_hold", pos=[0, 0, 0.02], size=[0.005, 0, 0])

    if furnish:
        _furnish(s, wb, layout, rooms)

    if dirt:
        rng = np.random.default_rng(3)
        # crumbs on the worktop left of the sink and dirt on the living-room floor: small loose discs
        for i in range(12):
            p = [left0 + 0.12 + rng.uniform(0, 0.6), ky + rng.uniform(-0.2, 0.15), kt + 0.006]
            b = wb.add_body(name=f"crumb{i}", pos=p)
            b.add_freejoint()
            b.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.012, 0.005, 0], material="dirt", mass=0.002)
        for i in range(20):
            p = [rng.uniform(4.6, 8.4), rng.uniform(2.0, 3.6), 0.004]
            b = wb.add_body(name=f"dirt{i}", pos=p)
            b.add_freejoint()
            b.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.015, 0.003, 0], material="dirt", mass=0.002)

    if sheet or flex:
        s = with_cloth(s, ([sheet_xml(layout)] if sheet else []) + flex)
    return s


_count: dict[str, int] = {}


def _attach_item(s, item, x, y, yaw_deg, z, name=None):
    """Place a converted SimReady item; z None = on whatever it stands on is left to the physics (dropped from 2 cm
    above the height it is listed at). Returns its info, or None if it is not converted."""
    import simready

    if not (simready.mjcf_dir(item) / "model.xml").exists():
        return None
    _count[item] = _count.get(item, 0) + 1
    name = name or f"{item}_{_count[item]}"
    info = simready.info(item)
    simready.attach(s, item, pos=(x, y, z), yaw=np.radians(yaw_deg), name=name)
    return info


SURFACE_Z = {   # where small items stand when FURNITURE gives no z
    "bedside_lamp": 0.9, "cleaning_soap_dispenser": 0.86,
}


def room_of(layout: Layout, x: float, y: float) -> str:
    if x < layout.living_x:
        return "bedroom" if y > layout.bed_wall_y else ("hall" if x > layout.bed_door_x[0] - 0.1 else "bathroom")
    return "kitchen" if y > 4.4 else "living"


def _furnish(s, wb, layout: Layout = L, rooms: tuple | None = None):
    _count.clear()
    if not _simready_ok():
        return
    for item, x, y, facing, z in FURNITURE:
        if rooms is not None and room_of(layout, x, y) not in rooms:
            continue
        zz = z if z is not None else SURFACE_Z.get(item, 0.9) + 0.01
        yaw = facing - FRONT.get(item, -90)
        if _attach_item(s, item, x, y, yaw, zz) is None and item in FALLBACK:
            h = FALLBACK[item]
            wb.add_geom(name=f"{item}_box_{x:.2f}_{y:.2f}", type=mujoco.mjtGeom.mjGEOM_BOX,
                        pos=[x, y, (z or 0) + h[2]], size=list(h), material="cabinet")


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
 <contact condim="3" solref="0.01 1" selfcollide="none" friction="0.9 0.01 0.001" contype="4" conaffinity="1"/>
 <edge equality="true" damping="0.02"/>
</flexcomp>"""
