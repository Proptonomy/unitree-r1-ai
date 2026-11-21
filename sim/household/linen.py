"""Bed linen for the household simulation: a duvet, its cover, pillows and pillowcases, and their start states.

Cloth (MuJoCo flex): the duvet (a cloth grid, 1.6 kg), the duvet cover and the pillowcases (bags: two cloth layers
joined on three sides, bags.py). Pillows are rigid boxes (0.7 x 0.44 x 0.12 m, 0.6 kg).

Start states. A cover or a case "started": its closed end pulled over the far end of the duvet or pillow, the rest
bunched up there, the opening part-way along (about 40 % in). That state is made by running it backwards in a small
side simulation (cloth and the surface it lies on, no robot): put the cover fully on, hold the duvet still, drag the
opening toward the closed end. The result (cloth vertex positions, pillow poses) is cached by a hash of every
parameter, and loaded into the full scene (`apply`). Getting the closed end over the far end in the first place
(people reach inside the cover to its far corners) is not simulated: see docs/household-sim.md.

The measured method that puts them on (bags.py, docs/household-sim.md): grip a hand's width of the opening on both
layers at once and pull 0.3 m along the duvet/pillow, alternating the sides of the bed for the duvet.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, replace
from pathlib import Path

import mujoco
import numpy as np

import bags

CACHE = Path(os.environ.get("R1AI_HOUSEHOLD_CACHE", Path.home() / ".cache/r1ai/household")) / "linen"
VERSION = 24          # bump when prepare() changes how a start state is made (it is part of the cache key)


@dataclass(frozen=True)
class Spec:
    # two single duvets side by side on the double bed (Nordic and many hotels), covers open on the short end
    duvet_size: tuple = (0.74, 1.85)
    duvet_count: tuple = (4, 10)
    duvet_mass: float = 0.9
    cover_size: tuple = (0.86, 2.02)
    # 9 points across (was 5): bags.bag_points puts the side seams at mid-height and the first inner column at +-gap, so
    # on a 21.5 cm grid the cover's top layer was ~1 cm above the duvet's long edges where the two cloths' radii need
    # 2.8 cm. With inextensible edges (VERSION 21+) the cover clamped the duvet: 150 N on an 8.8 N duvet, the fully-on
    # cover tented to 1.05 m, and a pull slid at the fist limit with the duvet held. At 9 points: flat (duvet top
    # 0.634 m), 53 N, a held pull gains 0.48 -> 0.76 in 3 strokes at ~25 N (sim/teleop/cloth_bench.py; 7 points: still
    # humped, 0.69-0.72 m). Costs ~2x the cover's contacts (169 vertices, was 85).
    cover_count: tuple = (9, 11)
    cover_gap: float = 0.035
    cover_mass: float = 0.5
    pillow_half: tuple = (0.22, 0.35, 0.06)       # x, y (length), z
    pillow_mass: float = 0.6
    pillow_round: float = 0.0                     # edge radius (m): > 0 makes the pillow a rounded block (a mesh)
    # a squashy pillow (memory foam) as a soft contact; damping ratio > 1 makes it come back slowly. None: MuJoCo's
    # stiff default. MuJoCo's soft contacts act on acceleration, so a light cloth point sinks as deep as a heavy hand:
    # the case keeps its own stiff contact on the pillow (case_priority above pillow_priority) and only the hands
    # (priority 0) get the pillow's. (Mixing weights instead, solmix 1000 against the hands' 1, did not: a 5 N palm
    # sank 5.4 cm against 1.6 cm with priority, measured.)
    pillow_solref: tuple | None = None
    pillow_solimp: tuple | None = None
    pillow_priority: int = 0
    pillow_friction: float = 0.8
    case_size: tuple = (0.54, 0.80)
    case_count: tuple = (6, 8)
    case_gap: float = 0.075
    case_mass: float = 0.12
    case_radius: float = 0.006                    # the case cloth's contact radius (half its contact thickness)
    case_solref: float = 0.01                     # its contact time constant (s)
    case_selfcollide: str = "none"                # "auto": its two layers collide with each other
    case_priority: int = 1                        # its contact priority (the mattress is 2: its friction wins at 1)
    started: float = 0.42                         # how far the cover is on at the start (share of its length)
    # the duvet's body: its flex radius is half its thickness; its contact (solref, solimp) sets how it gives under a
    # hand or a cover; bend (Young's modulus, Pa, over bend_t m of shell) makes it billow instead of folding like
    # paper (None: no bending stiffness). The defaults are the robots' duvet since VERSION 21.
    duvet_radius: float = 0.02
    duvet_solref: tuple = (0.01, 1.0)
    duvet_solimp: tuple | None = None
    duvet_bend: float | None = None       # (needs integrator="discrete": not usable in the implicitfast scenes)
    duvet_bend_t: float = 0.01
    # MuJoCo takes a contact's parameters from the higher-priority side: the cover (priority 1, friction 0.35) wins
    # against a priority-0 duvet, so the duvet's softness never applied to cover contacts. A soft duvet gets priority
    # 2 and the cover's friction, so its contact (and the cover's easy slide) applies between them
    duvet_priority: int = 0
    duvet_friction: float = 0.8
    cover_radius: float = 0.008
    # the mattress (with its sheet) in the side model: 0.9 at priority 2 wins every cloth-on-mattress contact and
    # doubles the drag of a duvet on it (sim/household/gpu_cloth/README.md, duvet_pull); a cotton sheet is ~0.4
    support_friction: float = 0.9
    case_friction: float | None = None    # the cases' friction (None: CASE_FRICTION, which scenes may set)
    case_started: float = 0.5                     # the cases: half on (their openings 0.35 m from the bare end)


S = Spec()
# A Nordic single duvet (140 x 200 cm, the standard in Norway, one per sleeper even on a double bed) and its cover, at
# real sizes and weights: an all-season synthetic fill with its shell ~1.1 kg; a cotton percale cover (~115 g/m2,
# 2 x 2.9 m2) ~0.65 kg, a few cm bigger than the duvet all round. Grids at about the robots' spacing (~11 x 20 cm on
# the cover, ~23 x 20 cm on the duvet). The duvet is thick and soft (radius = half its loft, a soft contact that gives
# under a hand or a cover), and the cover's layers leave a palm's room over it at the mouth. Used by the teleop game
# (sim/teleop); the robots' scenes keep S (two 0.74 m duvets side by side) until their tasks take one centred duvet.
NORDIC = Spec(duvet_size=(1.40, 2.00), duvet_count=(5, 9), duvet_mass=1.1,
              cover_size=(1.60, 2.10), cover_count=(13, 11), cover_mass=0.65, cover_gap=0.07, support_friction=0.4,
              duvet_radius=0.04, duvet_solref=(0.04, 1.0), duvet_solimp=(0.2, 0.95, 0.04),
              duvet_priority=2, duvet_friction=0.35)
# The pillow and case of the first human demonstrations (docs/human-demos.md): a stiff foam pillow with rounded edges,
# about 32 x 50 x 11 cm and 0.9 kg (sizes estimated from the video with the hand as the scale, +-20 %; replace with
# measured ones), in a cotton case a little bigger. The case is the fine one from sim/teleop/fine_case.py (2026-11-04):
# at the old 6 x 8 points (15 cm triangles, no self-collision) the pillow passed between the case's points, its
# triangles 6 cm into the pillow in every frame of the best bot run; at ~4 cm points, a 1.2 cm contact radius, stiff
# contact (0.008 s) and self-collision the points stayed within 3 mm, and the rest was the box's sharp edges
# (rounded here). Memory foam squashes and comes back slowly: a soft, overdamped contact for the hands (the case keeps
# its stiff one: with the pillow's, the case sank 5 cm into it and a fully-on case read 42 % inside), friction 0.5.
# The case at priority 3 also takes its own friction (0.5, cotton on cotton) on the mattress instead of the sheet's 0.9. An 8 x 10 cm palm sinks 1.6 / 2.9 / 4.5 cm at
# 5 / 20 / 50 N (real 11 cm memory foam, ~2-5 kPa at 25 % strain: about 1 / 3 / 5 cm); timeconst 0.2 or a softer
# solimp let a 50 N palm through the pillow (sweep 2026-11-04).
FOAM = Spec(pillow_half=(0.16, 0.25, 0.055), pillow_mass=0.9, pillow_round=0.03,
            pillow_solref=(0.15, 1.5), pillow_solimp=(0.7, 0.95, 0.12), pillow_priority=2, pillow_friction=0.5, case_priority=3,
            case_size=(0.40, 0.60), case_count=(11, 16), case_gap=0.07, case_mass=0.08,
            case_radius=0.012, case_solref=0.008, case_selfcollide="auto")
# A fluffy (fibre) pillow, overstuffed for its case as real ones are: 0.34 x 0.52 x 0.15 m, its cross-section 0.98 m
# round against the case's 0.80 (FOAM: 0.86), so it has to be squeezed in rather than slid; much softer (it gives
# where the case presses: a wider, softer contact) and lighter (0.7 kg), rounder.
# Its contact wins over the case's (priority 4 > 3): with the case's stiff one, as FOAM has, the case could not press
# into it at all and it went in like a block 22 % too big (the case bunched up at its end). Winning also on the
# mattress, a very soft contact (0.3 s, 18 cm) sank it 7 cm into the bed: firm enough to rest, a few cm of give.
FLUFFY = replace(FOAM, pillow_half=(0.17, 0.26, 0.075), pillow_mass=0.7, pillow_round=0.05,
                 pillow_solref=(0.06, 1.0), pillow_solimp=(0.6, 0.95, 0.05), pillow_priority=4)
# Long-side opening pillowcases (domestic / Nordic envelope style: wide 60 cm opening along the long edge, shallow 40 cm
# insertion depth, vs standard hotel short-side bag cases above which open on the 40 cm short edge with a 60 cm tunnel).
FOAM_LONG = replace(FOAM, pillow_half=(0.25, 0.16, 0.055), case_size=(0.60, 0.40), case_count=(16, 11))
FLUFFY_LONG = replace(FLUFFY, pillow_half=(0.26, 0.17, 0.075), case_size=(0.60, 0.40), case_count=(16, 11))
# (measured with sim/teleop/cloth_bench.py, 2026-11-03: the fully-on cover settles flat, duvet top 0.667 m against
# 0.643 lying flat, still; a scripted player with honest grips (cover + duvet held together at the head end, the
# opening's edge pulled 0.3 m a stroke, its two sides taking turns) puts it on, 0.41 -> 0.92 in 10 strokes. Stiffer
# duvet contact (solref 0.03, solimp 0.5): humped 0.78 m and stuck near 0.5)
# Contact groups: the sheet (contype 4) touches the mattress, the robot and rigid things but not the duvet, the cover
# or the cases (contype 2, conaffinity 3), which touch each other, the mattress and the robot. With sheet-on-duvet
# cloth contact the stack curled up and crept off the bed by itself (measured); the sheet is thin, so the duvet
# resting on the mattress through it changes little.
SHEET_T = 0.0
CLOTHS = {"cover": ("duvet1", "cover1", "duvet2", "cover2"), "case": ("case1", "case2")}
DUVETS = (1, 2)   # the cloths each kind of start state adds


def duvet_xml(spec: Spec, center, name: str = "duvet1") -> str:
    (sx, sy), (nx, ny) = spec.duvet_size, spec.duvet_count
    r = spec.duvet_radius
    imp = f' solimp="{" ".join(str(v) for v in spec.duvet_solimp)}"' if spec.duvet_solimp else ""
    bend = (f'\n <elasticity young="{spec.duvet_bend}" poisson="0" thickness="{spec.duvet_bend_t}" elastic2d="bend"/>'
            if spec.duvet_bend else "")
    # (the grid's z spacing only has to exceed the flex's thickness: MuJoCo refuses a radius over half of it)
    return f"""<flexcomp name="{name}" type="grid" dim="2" count="{nx} {ny} 1" spacing="{sx / (nx - 1):.4f} {sy / (ny - 1):.4f} {max(0.05, 2.5 * r):.3f}"
  pos="{center[0]} {center[1]} {center[2]}" radius="{r}" mass="{spec.duvet_mass}" rgba="0.98 0.97 0.92 1">
 <contact condim="3" solref="{spec.duvet_solref[0]} {spec.duvet_solref[1]}"{imp} selfcollide="none" friction="{spec.duvet_friction} 0.01 0.001" contype="2" conaffinity="3"{f' priority="{spec.duvet_priority}"' if spec.duvet_priority else ""}/>
 <edge equality="true" damping="0.05"/>{bend}
</flexcomp>"""


def cover_xml(spec: Spec, center, yaw=0.0, name: str = "cover1", rgba=(0.45, 0.62, 0.86, 1.0)) -> str:
    return bags.bag_xml(name, center=center, size=spec.cover_size, count=spec.cover_count, gap=spec.cover_gap,
                        mass=spec.cover_mass, yaw=yaw, rgba=rgba, radius=spec.cover_radius)


def case_xml(spec: Spec, name, center, yaw=0.0) -> str:
    return bags.bag_xml(name, center=center, size=spec.case_size, count=spec.case_count, gap=spec.case_gap,
                        mass=spec.case_mass, yaw=yaw, rgba=(0.45, 0.62, 0.86, 1.0), radius=spec.case_radius,
                        friction=CASE_FRICTION if spec.case_friction is None else spec.case_friction,
                        solref=spec.case_solref, selfcollide=spec.case_selfcollide, priority=spec.case_priority)
    # (cases keep 0.8: at the covers' 0.35 a case pushed back to half on sprang back over the rigid pillow to 85-92 %
    # by itself, measured; the pillow-in-case method was measured at 0.8)


def rounded_box(half, r: float, n: int = 4) -> np.ndarray:
    """Points on a box of half sizes `half` whose edges and corners are rounded to radius r (a convex hull of them is
    the shape: MuJoCo collides meshes by their hull)."""
    core = np.asarray(half, float) - r
    a = np.linspace(0, np.pi / 2, n)
    octant = np.array([[np.cos(t) * np.cos(p), np.sin(t) * np.cos(p), np.sin(p)] for t in a for p in a])
    pts = [np.sign(c) * (core + r * octant) for c in np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3)]
    return np.unique(np.round(np.concatenate(pts), 6), axis=0)


def add_pillow(s: mujoco.MjSpec, spec: Spec, name, pos, yaw=0.0):
    b = s.worldbody.add_body(name=name, pos=list(pos), quat=[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
    b.add_freejoint()
    common = {"name": name, "mass": spec.pillow_mass, "rgba": [0.97, 0.97, 0.99, 1],
              "friction": [spec.pillow_friction, 0.01, 0.001], "priority": spec.pillow_priority}
    if spec.pillow_solref:
        common["solref"] = list(spec.pillow_solref)
    if spec.pillow_solimp:
        common["solimp"] = list(spec.pillow_solimp) + [0.5, 2.0]
    if PILLOW_LINKS and name == "pillow1":
        # articulated: the named body is the middle third, an end section hinged to each side (pitch and yaw) with a
        # spring: pushed against a snag it folds, as a real pillow does and a rigid box cannot. The sim keeps using the
        # one name; hand_gap also sees the end sections.
        k, damp = PILLOW_LINKS
        hx, hy, hz = spec.pillow_half
        part = (hx, hy / 3.0, hz)
        cmn = dict(common, mass=spec.pillow_mass / 3.0)
        s.add_mesh(name=f"{name}_shape", uservert=rounded_box(part, min(spec.pillow_round, hy / 3.0 - 0.005)).ravel().tolist())
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"{name}_shape", **cmn)
        for sign, tag in ((1.0, "a"), (-1.0, "b")):
            c = b.add_body(name=f"{name}_{tag}", pos=[0.0, sign * 2.0 * hy / 3.0, 0.0])
            for jn, axis in (("pitch", [1.0, 0.0, 0.0]), ("yaw", [0.0, 0.0, 1.0])):
                c.add_joint(name=f"{name}_{tag}_{jn}", type=mujoco.mjtJoint.mjJNT_HINGE, axis=axis,
                            pos=[0.0, -sign * hy / 3.0, 0.0], stiffness=[k], damping=[damp],
                            range=[-1.3, 1.3], limited=mujoco.mjtLimited.mjLIMITED_TRUE)
            c.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"{name}_shape", **dict(cmn, name=f"{name}_{tag}"))
        return b
    if spec.pillow_round > 0:
        s.add_mesh(name=f"{name}_shape", uservert=rounded_box(spec.pillow_half, spec.pillow_round).ravel().tolist())
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"{name}_shape", **common)
    else:
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=list(spec.pillow_half), **common)
    return b


# ---- where things are in the apartment ------------------------------------------------------------------------------
def cover_places(layout) -> list[tuple]:
    """The two duvets and their covers lie side by side on the bed (duvet 1 on the left, -x), openings toward the foot."""
    cx, cy = layout.bed_center
    z = layout.mattress_top + SHEET_T + 0.06
    return [(cx - 0.44, cy - 0.03, z), (cx + 0.44, cy - 0.03, z)]   # 2 cm apart: overlapping covers start inside each other


def cover_place(layout) -> tuple:
    return cover_places(layout)[0]


CASE_AT = "foot"      # "head": the pillows in their old cases at the head of the bed, as found (strip_bed)
CASE_ONE = False      # one pillow, in the middle of the bed's width (the single-pillow scenes)
CASE_APART = None     # (dx, dy): the case lies flat this far from its bare pillow instead of over it (pillow_on)
CASE_FRICTION = 0.8   # the case's friction (scenes may lower it: pillow_scenes' case_mu)
PILLOW_XY = None      # (x, y): where the one pillow lies (CASE_ONE), instead of the middle of the foot end
EXTRA_CASE = None     # (dx, dy): also a second, flat case (case2) this far from the first pillow (the pillow swap)
PILLOW_YAW = 0.0      # rad: the one pillow (and its cases, their offsets turned with it) turned about the vertical
CASE_TURNS = True     # a case lying apart turns with the pillow (False: it stays square to the bed)
PILLOW_LINKS = None   # (stiffness N m/rad, damping): pillow1 as three hinged sections instead of a rigid block


def case_places(layout) -> list[tuple]:
    """Two pillows side by side at the foot of the bed, length along the bed, their bare ends at the foot edge (a robot
    at the foot holds that end with one hand and pulls the case with the other), case openings toward the foot."""
    cx, cy = layout.bed_center
    foot = cy - layout.bed_size[1] / 2
    # bare ends over the foot edge, centre 0.12 m in (still resting on the mattress): further in, the started case's
    # opening was 0.5-0.7 m out of the robots' reach from where they can stand behind the bed frame (measured)
    y = foot + 0.12
    z = layout.mattress_top + SHEET_T + 0.075
    if CASE_AT == "head":     # on the duvets near the head, cases' closed ends to the headboard, openings toward the foot
        y = cy + layout.bed_size[1] / 2 - 0.47
        z = layout.mattress_top + SHEET_T + 0.15
    if CASE_ONE:
        return [(PILLOW_XY[0], PILLOW_XY[1], z) if PILLOW_XY else (cx, y, z)]
    return [(cx - 0.36, y, z), (cx + 0.36, y, z)]


def helpers_off(m: mujoco.MjModel, d: mujoco.MjData):
    """Switch off every helper, pinch and grip constraint, but not the cloth's own edge constraints (mjEQ_FLEX):
    `d.eq_active[:] = 0` turned those off too, and every start state up to VERSION 20 settled limp (a 24 N pull
    stretched a case from 0.82 to 1.18 m: measured on the pillow bench)."""
    d.eq_active[m.eq_type != mujoco.mjtEq.mjEQ_FLEX] = 0


# ---- start states by running backwards, cached ------------------------------------------------------------------
def _key(kind: str, spec: Spec, support: dict) -> str:
    h = hashlib.sha1(json.dumps([VERSION, kind, spec.__dict__, support], sort_keys=True, default=list).encode()).hexdigest()
    return h[:16]


def _side_model(kind: str, spec: Spec, support: dict):
    """A small model: the support box (mattress), the linen, and two mocap helpers with connect constraints."""
    sx, sy, sz = support["half"]
    cxy = support["center"]
    xml = [f"""<mujoco><option timestep="0.004" integrator="implicitfast" solver="CG" jacobian="sparse" iterations="30"
 cone="elliptic"/><worldbody><geom type="plane" size="6 6 .1"/>
<geom name="support" type="box" size="{sx} {sy} {sz}" pos="{cxy[0]} {cxy[1]} {sz}" friction="{spec.support_friction} 0.01 0.001"
 priority="2"/>""" + (f"""
<geom name="frame" type="box" size="{sx + 0.04} {sy + 0.04} 0.15" pos="{cxy[0]} {cxy[1]} 0.15"/>
<geom name="headboard" type="box" size="{sx + 0.06} 0.03 0.55" pos="{cxy[0]} {cxy[1] + sy + 0.06} 0.55"/>
<geom name="wall" type="box" size="4 0.05 1.2" pos="{cxy[0]} {support['wall_y'] + 0.05} 1.2"/>""" if "wall_y" in support else "") + """
<body name="pin" mocap="true" pos="0 0 2"/><body name="pull" mocap="true" pos="0 0 2"/>"""]
    if kind == "cover":
        for k, c in zip(support.get("ids", DUVETS), support["places"]):
            xml += [duvet_xml(spec, c, f"duvet{k}"), cover_xml(spec, c, name=f"cover{k}")]
    xml.append("</worldbody></mujoco>")
    s = mujoco.MjSpec.from_string("\n".join(xml))
    if kind == "case":
        built = support["places"]
        for k, c in enumerate(built):
            add_pillow(s, spec, f"pillow{k + 1}", c)
        spare = support.get("spare_cases", [])             # cases with no pillow (a new case for a swap)
        s = _with_flex(s, [case_xml(spec, f"case{k + 1}", c) for k, c in enumerate(list(built) + list(spare))])
    return s


def _with_flex(s, flexcomps):
    xml = s.to_xml()
    i = xml.rindex("</worldbody>")
    return mujoco.MjSpec.from_string(xml[:i] + "\n".join(flexcomps) + xml[i:])


def _verts(m, d, name):
    f = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, name)
    a, n = m.flex_vertadr[f], m.flex_vertnum[f]
    return d.flexvert_xpos[a:a + n].copy(), m.flex_vertbodyid[a:a + n]


def _prepare_cover_pair(layout, spec, support) -> dict:
    return _prepare_side("cover", layout, spec, support)


def prepare(kind: str, layout, spec: Spec = S) -> dict:
    """Run the start state backwards (cached). kind 'cover': the duvet on the bed with its cover started;
    kind 'case': both pillows at the foot of the bed with their cases started. Returns {cloth: vertex positions,
    pillow: (pos, quat)}."""
    cx, cy = layout.bed_center
    bw, bl = layout.bed_size
    top = layout.mattress_top
    # the support is the mattress plus the sheet lying on it (the cloth's thickness): without it the bags' bottom
    # layers start inside the sheet in the full scene and get pushed out (measured)
    support = {"half": [bw / 2, bl / 2, (top + SHEET_T) / 2], "center": [cx, cy], "wall_y": layout.room[1]}
    if kind == "cover":
        support["places"] = [list(p) for p in cover_places(layout)]
    else:
        support["places"] = [list(p) for p in case_places(layout)]
    path = CACHE / f"{kind}-{_key(kind, spec, support)}.json"
    if path.exists():
        return json.loads(path.read_text())
    if kind == "cover" and "ids" not in support:
        # each duvet and its cover in a side simulation of its own (together, the second pair went unstable)
        out = {}
        for k, c in zip(DUVETS, support["places"]):
            out.update(_prepare_cover_pair(layout, spec, dict(support, places=[c], ids=[k])))
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out))
        return out
    out = _prepare_side(kind, layout, spec, support)
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    return out


def _prepare_side(kind: str, layout, spec: Spec, support: dict) -> dict:
    s = _side_model(kind, spec, support)
    # connect constraints from the two helpers to every cloth vertex body (and the pillows), inactive
    n_case = len(support["places"]) if kind == "case" else 0       # the single-pillow scenes place one (CASE_ONE)
    names = ([f"{c}{k}" for k in support["ids"] for c in ("duvet", "cover")] if kind == "cover"
             else [f"case{k + 1}" for k in range(n_case)])
    m0 = s.compile()
    for nm in names:
        f = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_FLEX, nm)
        for k in range(m0.flex_vertnum[f]):
            for h in ("pin", "pull"):
                s.add_equality(name=f"{h}_{nm}_{k}", type=mujoco.mjtEq.mjEQ_CONNECT, name1=h, name2=f"{nm}_{k}",
                               objtype=mujoco.mjtObj.mjOBJ_BODY, active=False, solref=[0.02, 1], data=np.zeros(12))
    if kind == "case":
        for k in range(1, n_case + 1):
            s.add_equality(name=f"pin_pillow{k}", type=mujoco.mjtEq.mjEQ_WELD, name1="pin", name2=f"pillow{k}",
                           objtype=mujoco.mjtObj.mjOBJ_BODY, active=False, data=np.zeros(11 + 1))
    m = s.compile()
    d = mujoco.MjData(m)

    def steps(sec):
        for _ in range(int(sec / m.opt.timestep)):
            mujoco.mj_step(m, d)

    def attach(helper, cloth, ks):
        mp = d.mocap_pos[m.body(helper).mocapid[0]]
        for k in ks:
            e = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, f"{helper}_{cloth}_{k}")
            b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{cloth}_{k}")
            m.eq_data[e, 0:3] = d.xpos[b] - mp
            m.eq_data[e, 3:6] = 0
            d.eq_active[e] = 1

    def drag(helper, delta, sec):
        i = m.body(helper).mocapid[0]
        p0 = d.mocap_pos[i].copy()
        n = int(sec / m.opt.timestep)
        for k in range(n):
            u = (k + 1) / n
            u = 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5
            d.mocap_pos[i] = p0 + u * np.asarray(delta)
            mujoco.mj_step(m, d)

    steps(1.0)
    if kind == "cover":
        for k, c in zip(support["ids"], support["places"]):
            P, _ = _verts(m, d, f"duvet{k}")
            d.mocap_pos[m.body("pin").mocapid[0]] = [c[0], c[1] - 0.9, c[2]]
            d.mocap_pos[m.body("pull").mocapid[0]] = [c[0], c[1] - 1.0, c[2]]
            mujoco.mj_forward(m, d)
            attach("pin", f"duvet{k}", list(range(len(P))))   # the whole duvet held flat (holding only its foot
            # part let the cover drag its head end into a 30 cm pile: measured)
            attach("pull", f"cover{k}", bags.opening(spec.cover_count))
            # drag the opening toward the head until about `started` of the duvet's length is still covered
            drag("pull", [0, spec.cover_size[1] * (1 - spec.started), 0.05], 3.0)
            # let the bunched cover settle with the duvet still held flat (released at once, the bunch sprang back
            # and pushed the duvet into a 30 cm tent: measured)
            for e in range(m.neq):
                if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_EQUALITY, e) or "").startswith("pull_"):
                    d.eq_active[e] = 0
            steps(2.0)
            helpers_off(m, d)
            # then free: with the cover slipping easily over the duvet (bags.BAG_FRICTION) the stack kept moving for
            # about 10 s after 0.3 s of this (0.18 m, coverage -0.07: measured), so let it come to rest first
            steps(8.0)
    else:
        # the case fully on, the pillow held still: slide the whole case, flat, toward its closed end until
        # `case_started` of the pillow is still covered (pushing only the opening back bunched the case, and the
        # bunch sprang back over the pillow by itself, from 50 % to 85-92 % on: measured)
        for k, c in enumerate(case_places(layout)):
            nm = f"case{k + 1}"
            e = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, f"pin_pillow{k + 1}")
            d.mocap_pos[m.body("pin").mocapid[0]] = d.xpos[m.body(f"pillow{k + 1}").id]
            m.eq_data[e, :] = 0
            m.eq_data[e, 6] = 1.0
            m.eq_data[e, 10] = 1.0
            d.eq_active[e] = 1
            P, _ = _verts(m, d, nm)
            d.mocap_pos[m.body("pull").mocapid[0]] = P.mean(axis=0)
            mujoco.mj_forward(m, d)
            attach("pull", nm, range(len(P)))
            drag("pull", [0, 2 * spec.pillow_half[1] * (1 - spec.case_started), 0.0], 2.0)
            helpers_off(m, d)
            steps(2.0)
    helpers_off(m, d)
    steps(1.0)
    out = {}
    for nm in names:
        P, _ = _verts(m, d, nm)
        out[nm] = P.round(5).tolist()
    if kind == "case":
        for k in range(1, n_case + 1):
            b = m.body(f"pillow{k}").id
            out[f"pillow{k}"] = [d.xpos[b].round(5).tolist(), d.xquat[b].round(6).tolist()]
    return out


def apply(m: mujoco.MjModel, d: mujoco.MjData, state: dict):
    """Put a prepared start state into the full scene: cloth vertices (slide joints: displacement from the vertex
    body's own position) and pillow poses."""
    for name, val in state.items():
        f = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, name)
        if f >= 0:
            a, n = m.flex_vertadr[f], m.flex_vertnum[f]
            bodies = m.flex_vertbodyid[a:a + n]
            P = np.asarray(val)
            for k, b in enumerate(bodies):
                j = m.body_jntadr[b]
                for ax in range(3):
                    d.qpos[m.jnt_qposadr[j + ax]] = P[k, ax] - m.body_pos[b][ax]
        else:
            b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
            if b >= 0:
                a = m.jnt_qposadr[m.body_jntadr[b]]
                d.qpos[a:a + 3] = val[0]
                d.qpos[a + 3:a + 7] = val[1]
    mujoco.mj_forward(m, d)


def inside(m: mujoco.MjModel, d: mujoco.MjData, bag: str, count, center, yaw, half_len) -> float:
    f = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, bag)
    a = m.flex_vertadr[f]
    P = d.flexvert_xpos[a:a + m.flex_vertnum[f]]
    return round(bags.covered(P, count, center, yaw, half_len), 3)
