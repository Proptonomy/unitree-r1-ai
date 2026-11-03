"""One Isaac Sim run, as worker.py's engine "isaac": the same settings in, the same JSON lines out (scene, frames,
events, summary), so the backend (server.py) and the browser show it like any MuJoCo run.

    C:/r1ai/isaac/.venv/Scripts/python.exe isaac_worker.py '{"task": "pillow_off", "robot": "h2"}'
    ... isaac_worker.py '{"smoke": true}'            an empty stage stepping: start time, steps per second, VRAM

Robot: the Unitree H2 with SharpaWave hands (h2_sharpa.py), imported from the URDF once (cached as USD), base
pinned (there is no walking policy for the H2), crouched at the bed (kin.py). Scene: scene.py (the small bed, one
rigid pillow, the case as a PhysX surface deformable on its own mesh, so its vertices are the browser's). Physics:
PhysX on the GPU (deformables need it), no rendering at all (headless; pillow_off / pillow_on are rated on measured
checks only, judge.py).

The hands, as in the MuJoCo scenes (manip.Pinch, sim.grip): fingers close by PD on their joints, and the hold is a
helper: pinched case vertices are bound (a vertex attachment, made at the pinch, removed at the release) to a pinch
body put on the hand's grasp point every physics step, and a gripped pillow is put there the same way. (Writing the
vertices' positions each step does not hold them: the solver pulls a written vertex back to its neighbours, 0.3 m
asked, 0.01-0.12 m got; PhysX has kinematic vertex targets for volume deformables only: probe() measures both.)

Isaac's world is the browser's shifted so the robot's pelvis is at the origin (a fixed base is pinned where the
articulation root is; moving it after import is avoidable trouble): OFFSET is added to every position sent.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "household"))

CACHE = Path(os.environ.get("R1AI_HOUSEHOLD_CACHE", Path.home() / ".cache/r1ai/household"))
DT = 1.0 / 120.0             # physics step (the surface deformable demo's rate); params "hz" changes it
IK_EVERY = 4                 # physics steps per IK solve while reaching (30 Hz), targets interpolated in between
# PD gains (N m / rad, N m s / rad). The base is pinned, so the legs only hold the crouch; arms stiff enough that
# gravity sags them little; the Wave's finger joints have 0.6-3.3 N m (URDF effort limits)
GAINS = [("hip|knee|ankle", 2000.0, 80.0), ("waist", 2000.0, 80.0), ("head", 200.0, 10.0),
         ("shoulder|elbow|wrist", 800.0, 40.0), ("thumb|index|middle|ring|pinky", 8.0, 0.3)]


def settings() -> dict:
    arg = sys.argv[1] if len(sys.argv) > 1 else "{}"
    if arg.startswith("@"):
        arg = open(arg[1:], encoding="utf-8").read()
    elif arg.startswith("b64:"):
        arg = base64.b64decode(arg[4:]).decode()
    return json.loads(arg)


# ---- the JSON stream: its own file descriptor; Kit's log (C++ and Python) goes to stderr -------------------------
_JSON = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
os.dup2(2, 1)
sys.stdout = sys.stderr
import worker as W  # noqa: E402  (worker.emit: the scene sent by hash, frames thinned when the reader falls behind)

W._OUT = W._Writer(out=_JSON)
emit = W.emit


def vram_mib() -> int | None:
    try:
        import subprocess
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return int(out.split()[0])
    except Exception:  # noqa: BLE001
        return None


CFG = settings()
DT = 1.0 / float((CFG.get("params") or {}).get("hz", 120))
W.KNOWN_SCENES.update(CFG.get("known_scenes") or [])
_t_boot = time.time()
_vram0 = vram_mib()
from isaacsim import SimulationApp  # noqa: E402

APP = SimulationApp({"headless": True, "width": 64, "height": 64, "renderer": "RaytracedLighting",
                     "disable_viewport_updates": True, "anti_aliasing": 0, "limit_cpu_threads": 8})
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402
from omni.physx.scripts import deformableUtils, physicsUtils  # noqa: E402
from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdPhysics  # noqa: E402

STARTUP_S = round(time.time() - _t_boot, 1)


def _stage():
    return omni.usd.get_context().get_stage()


def _physics(stage, gpu: bool = True):
    scene = UsdPhysics.Scene.Define(stage, "/World/physicsScene")
    scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr().Set(9.81)
    px = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
    px.GetTimeStepsPerSecondAttr().Set(int(round(1 / DT)))
    px.CreateEnableGPUDynamicsAttr().Set(gpu)
    px.CreateBroadphaseTypeAttr().Set("GPU" if gpu else "MBP")
    px.CreateSolverTypeAttr().Set("TGS")
    px.GetGpuMaxDeformableSurfaceContactsAttr().Set(1 << 20)
    # the tensor views (deformable nodes, joints) on the GPU too: on the default CPU view, reading a surface
    # deformable's nodes failed ("CpuSimulationView ... Failed to get deformable body simulation mesh nodal positions")
    SimulationManager.set_device("cuda:0" if gpu else "cpu")
    return scene


def smoke() -> dict:
    """An empty stage (a ground plane and one falling box): how long Isaac takes to start and to step."""
    stage = _stage()
    UsdGeom.Xform.Define(stage, "/World")
    _physics(stage)
    physicsUtils.add_ground_plane(stage, "/World/ground", "Z", 5.0, Gf.Vec3f(0.0), Gf.Vec3f(0.5))
    physicsUtils.add_rigid_box(stage, "/World/box", size=Gf.Vec3f(0.2), position=Gf.Vec3f(0, 0, 1.0), density=500.0)
    omni.timeline.get_timeline_interface().play()
    APP.update()
    SimulationManager.step(steps=10)
    t = time.time()
    n = 1200
    SimulationManager.step(steps=n)
    wall = time.time() - t
    return {"type": "summary", "smoke": True, "startup_s": STARTUP_S, "steps": n, "dt": DT,
            "steps_per_s": round(n / wall, 1), "realtime_factor": round(n * DT / wall, 2),
            "vram_before_mib": _vram0, "vram_mib": vram_mib()}


# ---- the robot ------------------------------------------------------------------------------------------------------
def robot_usd() -> Path:
    """The H2 + SharpaWave URDF converted to USD once (cached by the URDF's hash)."""
    import h2_sharpa
    urdf = h2_sharpa.build(CACHE)
    h = hashlib.sha1(urdf.read_bytes()).hexdigest()[:12]
    out = CACHE / "isaac" / "h2_sharpa" / f"usd-{h}"
    done = out / "DONE"
    if done.exists():
        return Path(done.read_text().strip())
    from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig
    out.mkdir(parents=True, exist_ok=True)
    stiff = {f".*({k}).*": s for k, s, _ in GAINS}
    damp = {f".*({k}).*": d for k, _, d in GAINS}
    cfg = URDFImporterConfig(urdf_path=str(urdf), usd_path=str(out), fix_base=True, merge_fixed_joints=False,
                             collision_type="Convex Hull", allow_self_collision=False, joint_drive_type="force",
                             joint_target_type="position", override_joint_stiffness=stiff,
                             override_joint_damping=damp)
    t = time.time()
    path = URDFImporter(cfg).import_urdf()
    print(f"URDF -> USD in {time.time() - t:.1f} s: {path}", file=sys.stderr, flush=True)
    done.write_text(str(path))
    return Path(path)


class IsaacPillow:
    """pillow_scenes.py's Sim calls (hold, reach, reach_over, grab, release, grip, grasp_point, body_pos, cloth_xyz,
    event, close) on Isaac Sim, for the H2 + SharpaWave."""

    def __init__(self, cfg: dict, apart: bool, rgba, robot: bool = True):
        import scene as S
        from kin import HOME, Kin
        self.S, self.cfg = S, cfg
        self.params = dict(cfg.get("params") or {})
        self.lay = S.layout(self.params, apart)
        self.kin = Kin(CACHE / "isaac" / "h2_sharpa" / "h2_sharpa.urdf", self.lay["robot"], 0.0)
        legs = self.kin.crouch(S.P(self.params, "crouch"))
        self.kin.set(HOME)
        self.cmd = {**self.kin.q(), **legs, **HOME}
        base, _ = self.kin.base
        self.offset = base.copy()                  # browser = Isaac + offset
        self.case = S.case_mesh(self.params, apart, self.lay)
        self.events, self.caption, self.t = [], "", 0.0
        self.fps = float(cfg.get("fps", 25.0))
        self.next_frame = 0.0
        self.pinched: dict = {}                   # side -> (vertex ids, offsets from the grasp point, attachment)
        self._n_attach = 0
        self.gripped: dict = {}                   # side -> pillow offset from the grasp point
        self.robot = robot
        self.virtual: dict = {}                   # no robot (cloth_bench): side -> a bodiless hand's grasp point
        self.wall0 = time.time()
        self._build(rgba)
        self.stream = robot
        if robot:
            emit(S.browser_scene(self.kin.scene(f"Isaac Sim {self._version()}: H2 + SharpaWave, {cfg['task']}"),
                                 self.case, rgba))
            self.kin.set(self.cmd)
            self._settle(0.5)

    @staticmethod
    def _version() -> str:
        try:
            from isaacsim.core.version import get_version
            return get_version()[0]
        except Exception:  # noqa: BLE001
            return ""

    # ---- building the stage ---------------------------------------------------------------------------------------
    def _build(self, rgba):
        S, off = self.S, self.offset
        stage = _stage()
        UsdGeom.Xform.Define(stage, "/World")
        _physics(stage)
        mat = lambda path, mu: self._material(stage, path, mu)
        floor_z = -off[2]
        physicsUtils.add_ground_plane(stage, "/World/ground", "Z", 5.0, Gf.Vec3f(0, 0, float(floor_z)), Gf.Vec3f(0.5))
        cx, cy = S.BED_CENTER
        bw, bl = S.BED_SIZE
        top = S.MATTRESS_TOP
        for name, pos, half, mu in (("frame", (0, 0, 0.15), (bw / 2 + 0.04, bl / 2 + 0.04, 0.15), 0.6),
                                    ("mattress", (0, 0, (top + 0.3) / 2), (bw / 2, bl / 2, (top - 0.3) / 2), 0.9),
                                    ("headboard", (0, bl / 2 + 0.06, 0.55), (bw / 2 + 0.06, 0.03, 0.55), 0.6)):
            c = UsdGeom.Cube.Define(stage, f"/World/bed_{name}")
            c.CreateSizeAttr(1.0)
            physicsUtils.set_or_add_translate_op(c, Gf.Vec3f(*(np.array([cx + pos[0], cy + pos[1], pos[2]]) - off)))
            physicsUtils.set_or_add_scale_op(c, Gf.Vec3f(*(2 * np.array(half))))
            UsdPhysics.CollisionAPI.Apply(c.GetPrim())
            physicsUtils.add_physics_material_to_prim(stage, c.GetPrim(), mat(f"/World/mat_{name}", mu))
        # the pillow: a rigid box
        p = self.lay["pillow"] - off
        pil = UsdGeom.Cube.Define(stage, "/World/pillow1")
        pil.CreateSizeAttr(1.0)
        physicsUtils.set_or_add_translate_op(pil, Gf.Vec3f(*p))
        physicsUtils.set_or_add_orient_op(pil, Gf.Quatf(1.0))
        physicsUtils.set_or_add_scale_op(pil, Gf.Vec3f(*(2 * np.array(S.PILLOW_HALF))))
        UsdPhysics.CollisionAPI.Apply(pil.GetPrim())
        UsdPhysics.RigidBodyAPI.Apply(pil.GetPrim())
        UsdPhysics.MassAPI.Apply(pil.GetPrim()).CreateMassAttr(S.PILLOW_MASS)
        physicsUtils.add_physics_material_to_prim(stage, pil.GetPrim(), mat("/World/mat_pillow", 0.8))
        # the case: a surface deformable on our own triangle mesh (no remeshing: its vertices are the browser's)
        mesh = UsdGeom.Mesh.Define(stage, "/World/case1")
        pts = self.case["points"] - off
        mesh.CreatePointsAttr([Gf.Vec3f(*v) for v in pts])
        mesh.CreateFaceVertexCountsAttr([3] * len(self.case["tris"]))
        mesh.CreateFaceVertexIndicesAttr([int(i) for i in np.asarray(self.case["tris"]).ravel()])
        mesh.CreateDisplayColorAttr([Gf.Vec3f(*rgba[:3])])
        if not deformableUtils.set_physics_surface_deformable_body(stage, mesh.GetPath()):
            raise RuntimeError("surface deformable setup failed")
        prim = mesh.GetPrim()
        prim.ApplyAPI("PhysxSurfaceDeformableBodyAPI")
        prim.GetAttribute("physxDeformableBody:selfCollision").Set(bool(S.P(self.params, "self_collision")))
        prim.GetAttribute("physxDeformableBody:solverPositionIterationCount").Set(int(S.P(self.params, "cloth_iters")))
        prim.ApplyAPI(PhysxSchema.PhysxCollisionAPI)
        PhysxSchema.PhysxCollisionAPI(prim).GetRestOffsetAttr().Set(0.003)
        PhysxSchema.PhysxCollisionAPI(prim).GetContactOffsetAttr().Set(0.009)
        thick = float(S.P(self.params, "cloth_thickness"))
        area = 2 * self.S.CASE_SIZE[0] * self.S.CASE_SIZE[1]
        dmat = "/World/mat_case"
        deformableUtils.add_surface_deformable_material(
            stage, dmat, density=self.S.CASE_MASS / area / thick, static_friction=0.8, dynamic_friction=0.8,
            youngs_modulus=float(S.P(self.params, "cloth_E")), poissons_ratio=0.3, surface_thickness=thick)
        physicsUtils.add_physics_material_to_prim(stage, prim, dmat)
        # the robot (its pelvis at the origin), and the arms and hands passing through the cloth as in the MuJoCo scenes
        # (sim._arms_through_cloth): the case moves only where a hand pinches it
        # the bodiless hands' pinch bodies, made before the simulation starts (a body added while it runs is not in
        # the tensor views: "Unresolved rigid dynamic index", measured). Dynamic, without gravity or collider, and put
        # where the hand is every step: a kinematic body moved through the tensor API did not carry its attachment
        # along (the vertex stayed with the body's authored pose, measured), and the tensor API has no kinematic targets
        for i, side in enumerate(("left", "right")):
            b = UsdGeom.Xform.Define(stage, f"/World/pinch_{side}")
            physicsUtils.set_or_add_translate_op(b, Gf.Vec3f(float(i), 0.0, 2.0))
            UsdPhysics.RigidBodyAPI.Apply(b.GetPrim())
            UsdPhysics.MassAPI.Apply(b.GetPrim()).CreateMassAttr(5.0)
            PhysxSchema.PhysxRigidBodyAPI.Apply(b.GetPrim()).CreateDisableGravityAttr(True)
        if self.robot:
            rob = stage.DefinePrim("/World/h2", "Xform")
            rob.GetReferences().AddReference(str(robot_usd()))
            # the importer's asset has a "Physics" variant set (mujoco | none | physics | physx) with nothing
            # selected: without a selection the robot had no joints and no rigid bodies (measured)
            rob.GetVariantSets().GetVariantSet("Physics").SetVariantSelection("physx")
            self._robot_tune(stage, S.P(self.params, "robot_collide"), S.P(self.params, "robot_iters"))
            rel = UsdPhysics.FilteredPairsAPI.Apply(prim).CreateFilteredPairsRel()
            if self.cfg.get("task") == "pillow_off" and S.P(self.params, "off_mode") == "reach_in" \
                    and S.P(self.params, "arm_in_cloth"):
                # every link but the right hand's and forearm's: those open the case from inside
                from pxr import Usd
                keep = ("right_wrist", "right_hand", "right_thumb", "right_index", "right_middle", "right_ring",
                        "right_pinky")
                n = 0
                for link in Usd.PrimRange(rob):
                    if link.HasAPI(UsdPhysics.RigidBodyAPI) and not any(k in link.GetName() for k in keep):
                        rel.AddTarget(link.GetPath())
                        n += 1
                print(f"case filtered against {n} robot links", file=sys.stderr, flush=True)
            else:
                rel.AddTarget("/World/h2")
        omni.timeline.get_timeline_interface().play()
        APP.update()
        from isaacsim.core.experimental.prims import Articulation, DeformablePrim, RigidPrim
        self.cloth = DeformablePrim("/World/case1", deformable_type="surface")
        self.pillow = RigidPrim("/World/pillow1")
        self.pins = {side: RigidPrim(f"/World/pinch_{side}") for side in ("left", "right")}
        SimulationManager.step(steps=1)
        nodes = self._nodes().shape[0]
        if nodes != len(self.case["points"]):
            raise RuntimeError(f"the case has {nodes} simulated vertices, {len(self.case['points'])} authored")
        if not self.robot:
            return
        self.art = Articulation("/World/h2")
        SimulationManager.step(steps=1)
        self.dofs = list(self.art.dof_names)
        missing = [n for n in self.kin.joints if n not in self.dofs]
        if missing:
            raise RuntimeError(f"joints not in the Isaac articulation: {missing[:5]}")
        self.art.set_dof_positions(np.array([[self.cmd.get(n, 0.0) for n in self.dofs]]))
        self._send_targets()

    @staticmethod
    def _robot_tune(stage, keep: str, iters):
        """robot_collide: all | hands (only the Wave hands collide) | none: with the base pinned, the legs and the
        torso only ever touch the bed frame. robot_iters: the articulation's solver position iterations."""
        from pxr import Usd
        root = stage.GetPrimAtPath("/World/h2")
        if iters is not None:
            for prim in Usd.PrimRange(root):
                if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                    PhysxSchema.PhysxArticulationAPI.Apply(prim).CreateSolverPositionIterationCountAttr(int(iters))
                    PhysxSchema.PhysxArticulationAPI(prim).CreateSolverVelocityIterationCountAttr(1)
        if keep == "all":
            return
        for prim in list(Usd.PrimRange(root)):     # instanced geometry cannot be edited: un-instance it first
            if prim.IsInstance():
                prim.SetInstanceable(False)
        n = 0
        for prim in Usd.PrimRange(root):
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                path = str(prim.GetPath())
                hand = any(w in path for w in ("thumb", "index", "middle", "ring", "pinky", "hand_C_MC"))
                if keep == "none" or not hand:
                    UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Set(False)
                    n += 1
        print(f"robot collisions off on {n} shapes", file=sys.stderr, flush=True)

    @staticmethod
    def _material(stage, path, mu):
        UsdPhysics.MaterialAPI.Apply(stage.DefinePrim(path, "Material"))
        m = UsdPhysics.MaterialAPI(stage.GetPrimAtPath(path))
        m.CreateStaticFrictionAttr(mu)
        m.CreateDynamicFrictionAttr(mu)
        return Sdf.Path(path)

    # ---- state ----------------------------------------------------------------------------------------------------
    def _nodes(self) -> np.ndarray:
        return self.cloth.get_nodal_positions()[0].numpy()[0]

    def q(self) -> dict:
        if not self.robot:
            return {}
        v = self.art.get_dof_positions().numpy()[0]
        return dict(zip(self.dofs, v.tolist()))

    def grasp_point(self, side: str) -> np.ndarray:
        """Where the hand's pinch is now (the measured joints through the same URDF): browser frame."""
        if not self.robot:
            return self.virtual[side].copy()
        self.kin.set(self.q())
        return self.kin.grasp(side)

    def body_pos(self, name: str = "pillow1") -> np.ndarray:
        return self.pillow.get_world_poses()[0].numpy()[0] + self.offset

    def body_mat(self) -> np.ndarray:
        w, x, y, z = self.pillow.get_world_poses()[1].numpy()[0]
        return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                         [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                         [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])

    def cloth_xyz(self, name: str = "case1") -> np.ndarray:
        return self._nodes() + self.offset

    def event(self, what: str, **kw):
        e = {"t": round(self.t, 2), "event": what, **{k: (round(v, 3) if isinstance(v, float) else v)
                                                       for k, v in kw.items()}}
        self.events.append(e)
        emit({"type": "event", **e})

    # ---- stepping -------------------------------------------------------------------------------------------------
    def _send_targets(self):
        if not self.robot:
            return
        self.art.set_dof_position_targets(np.array([[self.cmd.get(n, 0.0) for n in self.dofs]]))

    def _step(self):
        """One physics step with the helpers held: pinched vertices and a gripped pillow follow their hand."""
        if self.pinched or self.gripped:
            self.kin.set(self.q())
            for side in self.pinched:
                self._pin_to(side, self._gp(side))
            for side, off in self.gripped.items():
                self.pillow.set_world_poses(positions=(self._gp(side) - self.offset + off)[None])
                self.pillow.set_velocities(np.zeros((1, 3)), np.zeros((1, 3)))
        SimulationManager.step(steps=1)
        self.t += DT
        if self.t + 1e-9 >= self.next_frame:
            self.next_frame += 1.0 / self.fps
            self._frame()

    def _gp(self, side: str) -> np.ndarray:
        return self.virtual[side] if not self.robot else self.kin.grasp(side)

    def _frame(self):
        if not self.stream:
            return
        self.kin.set(self.q())
        pp, pq = self.pillow.get_world_poses()
        emit(self.S.frame(self.t, self.kin.poses(), pp.numpy()[0] + self.offset, pq.numpy()[0], self.cloth_xyz(),
                          self.caption))

    def _settle(self, sec: float):
        for _ in range(int(round(sec / DT))):
            self._step()

    def hold(self, sec: float):
        self._settle(sec)

    def _move(self, target: dict, sec: float):
        """Joint targets from where they are commanded to `target`, min-jerk over `sec`."""
        if not self.robot:
            return self._settle(sec)
        start = dict(self.cmd)
        n = max(1, int(round(sec / DT)))
        for k in range(1, n + 1):
            s = k / n
            s = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
            self.cmd.update({j: start.get(j, 0.0) + s * (v - start.get(j, 0.0)) for j, v in target.items()})
            self._send_targets()
            self._step()

    def reach(self, goals: dict, sec: float = 1.5, waist: bool = True, settle: float = 0.3, **_):
        """Hands to world points (browser frame) over `sec`: the grasp point's goal moves along a min-jerk path and
        the IK is solved on the commanded pose every IK_EVERY steps (the base is pinned: no closed loop needed)."""
        self.kin.set(self.cmd)
        start = {side: self.kin.grasp(side) for side in goals}
        goals = {side: np.asarray(g, dtype=float) for side, g in goals.items()}
        sec = max(sec, max(float(np.linalg.norm(goals[s] - start[s])) for s in goals) / 0.5)   # <= 0.5 m/s
        n = max(1, int(round(sec / DT)))
        prev = {j: self.cmd[j] for j in self.cmd}
        nxt = prev
        for k in range(0, n, IK_EVERY):
            s = min(1.0, (k + IK_EVERY) / n)
            s = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
            self.kin.set(self.cmd)
            nxt = {**self.cmd, **self.kin.ik({side: start[side] + s * (goals[side] - start[side]) for side in goals},
                                             waist=waist, iters=8)}
            for i in range(1, IK_EVERY + 1):
                self.cmd.update({j: prev[j] + i / IK_EVERY * (nxt[j] - prev[j]) for j in nxt})
                self._send_targets()
                self._step()
            prev = dict(nxt)
        self._settle(settle)
        err = {side: float(np.linalg.norm(self.grasp_point(side) - goals[side])) for side in goals}
        self.event("reached", err_m={k: round(v, 3) for k, v in err.items()})
        return err

    def reach_over(self, goals: dict, sec: float = 2.0, clear: float = 0.08, **kw):
        goals = {side: np.asarray(g, dtype=float) for side, g in goals.items()}
        here = {side: self.grasp_point(side) for side in goals}
        z = {side: max(here[side][2], goals[side][2]) + clear for side in goals}
        self.reach({side: np.array([here[side][0], here[side][1], z[side]]) for side in goals}, sec * 0.3, **kw)
        self.reach({side: np.array([goals[side][0], goals[side][1], z[side]]) for side in goals}, sec * 0.45, **kw)
        return self.reach(goals, sec * 0.25, **kw)

    def arms_home(self, sec: float = 1.0):
        from kin import HOME, WAIST
        self._move({**{j: 0.0 for j in self.cmd if "_joint" in j and any(a in j for a in (
            "shoulder", "elbow", "wrist"))}, **HOME, **{w: 0.0 for w in WAIST}}, sec)

    def move_virtual(self, goals: dict, sec: float):
        """Bodiless hands (no robot): grasp points moved straight to `goals` (browser frame), min-jerk."""
        start = {s: self.virtual[s].copy() for s in goals}
        n = max(1, int(round(sec / DT)))
        for k in range(1, n + 1):
            s = k / n
            s = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
            for side, g in goals.items():
                self.virtual[side] = start[side] + s * (np.asarray(g) - start[side])
            self._step()

    def hand(self, side: str, closed: float, sec: float = 0.4):
        if not self.robot:
            return
        self._move(self.kin.hand(side, closed), sec)

    def grab(self, side: str, cloths=None, verts: dict | None = None, radius: float = 0.1, max_pts: int = 10,
             groups: list | None = None) -> int:
        """manip.Pinch.close: up to max_pts case vertices within `radius` of the grasp point (an even share from each
        of `groups`, the bag's two layers), held at their offset from the hand until release."""
        self.hand(side, 1.0)
        gp = self.grasp_point(side)
        X = self.cloth_xyz()
        allowed = np.array(sorted(verts["case1"])) if verts else np.arange(len(X))
        dist = np.linalg.norm(X[allowed] - gp, axis=1)
        order = allowed[np.argsort(dist)]
        dsort = np.sort(dist)
        pick = []
        if groups:
            per = -(-max_pts // len(groups))
            for g in groups:
                gs = set(g)
                pick += [int(v) for v, dd in zip(order, dsort) if v in gs and dd <= radius][:per]
        else:
            pick = [int(v) for v, dd in zip(order, dsort) if dd <= radius][:max_pts]
        pick = pick[:max_pts]
        if pick:
            # the vertices bound to the hand's pinch body (OmniPhysicsVtxXformAttachment, made now, at their
            # offsets from the grasp point); the body is put on the grasp point every step (_step)
            self._pin_to(side, gp)
            self._n_attach += 1
            path = f"/World/case1/pinch_{side}_{self._n_attach}"
            a = _stage().DefinePrim(path, "OmniPhysicsVtxXformAttachment")
            a.CreateRelationship("omniphysics:src0").SetTargets([Sdf.Path("/World/case1")])
            a.CreateRelationship("omniphysics:src1").SetTargets([Sdf.Path(f"/World/pinch_{side}")])
            a.CreateAttribute("omniphysics:vtxIndicesSrc0", Sdf.ValueTypeNames.IntArray).Set(pick)
            a.CreateAttribute("omniphysics:localPositionsSrc1", Sdf.ValueTypeNames.Point3fArray).Set(
                [Gf.Vec3f(*map(float, v)) for v in X[pick] - gp])
            self.pinched[side] = (np.array(pick), X[pick] - gp, path)
        self.event("pinch", side=side, vertices=len(pick), cloth=["case1"])
        return len(pick)

    def _pin_to(self, side: str, point):
        pin = self.pins[side]
        pin.set_world_poses(positions=(np.asarray(point) - self.offset)[None])
        pin.set_velocities(np.zeros((1, 3)), np.zeros((1, 3)))

    def release(self, side: str):
        held = self.pinched.pop(side, None)
        if held:
            _stage().RemovePrim(held[2])
        self.hand(side, 0.0)
        self.event("release", side=side)

    def grip(self, tool: str, side: str, on: bool = True):
        if on:
            self.hand(side, 0.7)
            self.gripped[side] = self.body_pos() - self.grasp_point(side)
        else:
            self.gripped.pop(side, None)
            self.hand(side, 0.0)
        self.event("grip" if on else "let go", tool=tool, side=side)

    def close(self, **extra) -> dict:
        wall = time.time() - self.wall0
        t = time.time()
        SimulationManager.step(steps=120)        # the scene's own pace, no Python in between (not in sim_seconds)
        extra["raw_steps_per_s"] = round(120 / (time.time() - t), 1)
        extra["hz"] = round(1 / DT)
        out = {"sim_seconds": round(self.t, 2), "wall_seconds": round(wall, 1),
               "realtime_factor": round(self.t / max(1e-6, wall), 3), "events": self.events, "engine": "isaac",
               "isaac_version": self._version(), "startup_s": STARTUP_S, "vram_mib": vram_mib(),
               "vram_before_mib": _vram0, "case_vertices": len(self.case["points"]), "final_views": [], **extra}
        emit({"type": "summary", **out})
        return out


# ---- the two tasks: pillow_scenes.py's strokes on IsaacPillow ------------------------------------------------------
def inside(sim: IsaacPillow) -> float:
    import bags
    return bags.enclosed(sim.cloth_xyz(), sim.body_pos(), sim.body_mat(), sim.S.PILLOW_HALF)


def on_bed(sim: IsaacPillow) -> bool:
    S = sim.S
    p = sim.body_pos()
    return bool(abs(p[0] - S.BED_CENTER[0]) < S.BED_SIZE[0] / 2 + 0.05
                and abs(p[1] - S.BED_CENTER[1]) < S.BED_SIZE[1] / 2 + 0.05 and p[2] > S.MATTRESS_TOP)


def _withdraw(sim: IsaacPillow, sides=("left", "right")):
    sim.reach({s: sim.grasp_point(s) + np.array([0.0, 0.0, 0.15]) for s in sides}, 0.5)
    sim.arms_home(0.6)


def _finish(sim, result: dict) -> dict:
    result["case_inside"] = inside(sim)
    result["pillow_on_bed"] = on_bed(sim)
    result["case_on_bed"] = bool(np.mean(sim.cloth_xyz()[:, 2] > sim.S.MATTRESS_TOP - 0.05) > 0.5)
    result["fell"] = False            # the base is pinned: the H2 cannot fall here
    return sim.close(**result)


def _stroke_reach_in(sim: IsaacPillow, result: dict):
    """pillow_off, reach_in: the left hand takes both layers of the case near its closed end; the right goes to the
    opening at the height of the pillow's top, slides in along it, takes the pillow as deep inside as it reaches and
    draws it out toward the foot, the left holding the case (and drawing it a little toward the head)."""
    S = sim.S
    P = lambda k: S.P(sim.params, k)
    half = S.PILLOW_HALF
    by = sim.offset[1]
    p = sim.body_pos()
    C = sim.cloth_xyz()
    closed = C[sim.case["closed"]].mean(axis=0)
    opening = C[sim.case["top_edge"]].mean(axis=0)
    top = p[2] + half[2]
    take = np.array([closed[0], min(closed[1] - P("take_in"), by + 0.5), C[:, 2].max() + 0.01])
    sim.reach_over({"left": take}, 1.0, clear=0.05)
    n = sim.grab("left", radius=P("grip_r"), max_pts=int(P("max_pts")), groups=sim.case["layers"])
    result.setdefault("pinched", []).append(n)
    entry = np.array([p[0], max(opening[1] - 0.12, by - 0.55), top + 0.03])
    deep = np.array([p[0], min(opening[1] + P("reach_in"), p[1] + half[1] - 0.08, by + 0.15), top + 0.025])
    sim.caption = "the right hand goes into the case along the pillow"
    lp = sim.grasp_point("left")                  # the left hand stays where it holds the case
    here = sim.grasp_point("right")
    z = max(here[2], entry[2]) + 0.06
    sim.reach({"right": np.array([here[0], here[1], z]), "left": lp}, 0.4)
    sim.reach({"right": np.array([entry[0], entry[1], z]), "left": lp}, 0.6)
    sim.reach({"right": entry, "left": lp}, 0.4)
    sim.reach({"right": deep, "left": lp}, 1.2)
    result.setdefault("hand_in_m", []).append(round(float(deep[1] - opening[1]), 3))
    sim.grip("pillow1", "right")
    sim.caption = f"pull the pillow out ({inside(sim):.0%} still in)"
    out_y = max(deep[1] - P("pull_out"), by - 0.55)
    sim.reach({"right": np.array([deep[0], out_y, top + 0.05]),
               "left": sim.grasp_point("left") + np.array([0.0, P("hold_case"), 0.0])}, 2.0)
    sim.grip("pillow1", "right", on=False)
    sim.release("left")
    _withdraw(sim)


def run_off(cfg: dict) -> dict:
    """pillow_scenes.run_off: the left (head-side) hand takes both layers of the case near its closed end and draws
    it toward the head, the right holds the pillow near the opening and draws it toward the foot."""
    import scene as S
    sim = IsaacPillow(cfg, apart=False, rgba=S.DIRTY)
    P = lambda k: S.P(sim.params, k)
    result = {"task": "pillow_off", "robot": "h2", "params": {k: P(k) for k in S.PARAMS}}
    sim.caption = "a pillow in a dirty pillowcase"
    sim.hold(1.5)
    result["case_start"] = inside(sim)
    half = S.PILLOW_HALF
    for _ in range(int(P("strokes"))):
        if inside(sim) <= 0.08:
            break
        if P("off_mode") == "reach_in":
            _stroke_reach_in(sim, result)
            result.setdefault("case_after_stroke", []).append(inside(sim))
            continue
        sim.caption = f"hold the pillow, draw the case off ({inside(sim):.0%} still on)"
        by = sim.offset[1]
        p = sim.body_pos()
        C = sim.cloth_xyz()
        closed = C[sim.case["closed"]].mean(axis=0)
        take = np.array([closed[0], min(closed[1] - P("take_in"), by + P("reach_dy")), C[:, 2].max() + 0.01])
        hold = np.array([p[0], max(p[1] - half[1] + P("hold_in"), by - P("reach_dy")), p[2] + half[2] + 0.01])
        sim.reach_over({"left": take, "right": hold}, 1.2, clear=0.05)
        n = sim.grab("left", radius=P("grip_r"), max_pts=int(P("max_pts")), groups=sim.case["layers"])
        sim.grip("pillow1", "right")
        result.setdefault("pinched", []).append(n)
        lift = np.array([0, 0, P("lift")])
        sim.reach({"left": sim.grasp_point("left") + np.array([0.0, P("pull"), 0.0]) + lift,
                   "right": sim.grasp_point("right") + np.array([0.0, -P("push"), 0.0])}, 1.2)
        sim.release("left")
        sim.grip("pillow1", "right", on=False)
        _withdraw(sim)
        result.setdefault("case_after_stroke", []).append(inside(sim))
    return _finish(sim, result)


def run_on(cfg: dict) -> dict:
    """pillow_scenes.run_on, mode pull_over: the right hand lifts the top layer at the opening (opens it), the left
    holds the pillow still, and the right draws the open mouth over the pillow's end."""
    import scene as S
    sim = IsaacPillow(cfg, apart=True, rgba=S.CLEAN)
    P = lambda k: S.P(sim.params, k)
    result = {"task": "pillow_on", "robot": "h2", "params": {k: P(k) for k in S.PARAMS}}
    half = S.PILLOW_HALF
    sim.caption = "a bare pillow and a clean pillowcase"
    sim.hold(1.5)
    result["case_start"] = inside(sim)
    edge = sim.case["top_edge"]
    for _ in range(int(P("strokes"))):
        if inside(sim) >= 0.9:
            break
        sim.caption = f"open the case, pull it over the pillow ({inside(sim):.0%} in)"
        E = sim.cloth_xyz()[edge]
        g = E.mean(axis=0) + np.array([0, 0, P("above")])
        p = sim.body_pos()
        push = p + np.array([0.0, P("hold_dy"), half[2] + 0.01])
        sim.reach_over({"right": g, "left": push}, 1.2, clear=0.05)
        n = sim.grab("right", verts={"case1": edge}, radius=P("grip_r"), max_pts=int(P("max_pts")))
        result.setdefault("pinched", []).append(n)
        sim.reach({"right": sim.grasp_point("right") + np.array([0, 0, P("lift")]),
                   "left": sim.grasp_point("left")}, 0.6)
        sim.grip("pillow1", "left")
        sim.reach({"left": sim.grasp_point("left"),
                   "right": sim.grasp_point("right") + np.array([0.0, -P("pull"), 0.0])}, 1.2)
        sim.grip("pillow1", "left", on=False)
        sim.release("right")
        _withdraw(sim)
        result.setdefault("case_after_stroke", []).append(inside(sim))
    return _finish(sim, result)


def cloth_bench(cfg: dict) -> dict:
    """Is the PhysX surface deformable cloth? Three measures on the case, no robot (bodiless hands), plus speed:
      drape  the flat case moved so half of it overhangs the mattress's long side: how far its outer edge drops in
             2 s (cloth: about the 0.27 m overhang, down the side; a stiff sheet: about 0)
      slide  pillow_off's start: a bodiless hand takes both layers 0.12 m in from the closed end and pulls 0.25 m
             toward the head in 1 s while the pillow is held: how far the case and the pillow moved, the share on
      pinch  the case lifted 0.3 m by one corner of its closed end: how far the opening end hangs below the hand
             (cloth: about its 0.8 m length; a stiff sheet: about 0) and the fastest vertex (an explosion check)"""
    import scene as S
    out = {"type": "summary", "cloth_bench": True, "params": cfg.get("params") or {}}
    # drape
    sim = IsaacPillow(dict(cfg, task="cloth_bench"), apart=True, rgba=S.CLEAN, robot=False)
    X = sim.cloth_xyz()
    west = S.BED_CENTER[0] - S.BED_SIZE[0] / 2
    X[:, 0] += west - X[:, 0].mean()                       # centre line on the mattress's west edge
    sim.cloth.set_nodal_positions((X - sim.offset)[None])
    outer = X[:, 0] < X[:, 0].min() + 0.02
    z0 = float(X[outer, 2].mean())
    t = time.time()
    sim.hold(2.0)
    wall = time.time() - t
    Y = sim.cloth_xyz()
    out["drape_drop_m"] = round(z0 - float(Y[outer, 2].mean()), 3)
    out["drape_outer_x_m"] = round(float(Y[outer, 0].mean() - west), 3)
    out["realtime_factor_case_only"] = round(2.0 / wall, 2)
    t = time.time()
    SimulationManager.step(steps=240)             # the same scene stepped without Python in between
    out["raw_steps_per_s"] = round(240 / (time.time() - t), 1)
    out["hz"] = round(1 / DT)
    out["case_vertices"] = len(Y)
    APP.update()
    omni.timeline.get_timeline_interface().stop()
    omni.usd.get_context().new_stage()
    APP.update()
    # slide
    sim = IsaacPillow(dict(cfg, task="cloth_bench"), apart=False, rgba=S.DIRTY, robot=False)
    sim.hold(1.0)
    p0, c0, in0 = sim.body_pos(), sim.cloth_xyz().mean(axis=0), inside(sim)
    C = sim.cloth_xyz()
    closed = C[sim.case["closed"]].mean(axis=0)
    sim.virtual = {"left": np.array([closed[0], closed[1] - 0.12, C[:, 2].max() + 0.01]), "right": p0.copy()}
    n = sim.grab("left", radius=S.P(sim.params, "grip_r"), max_pts=int(S.P(sim.params, "max_pts")),
                 groups=sim.case["layers"])
    sim.grip("pillow1", "right")
    t = time.time()
    sim.move_virtual({"left": sim.virtual["left"] + [0, 0.25, 0.06]}, 1.0)
    wall = time.time() - t
    ids, offs, _ = sim.pinched.get("left", ([], [], None))
    held = sim.cloth_xyz()
    out["slide_pinch_err_m"] = round(float(np.abs(held[ids] - (sim.virtual["left"] + offs)).max()), 4) if len(ids) else None
    out["slide_case_dy_held_m"] = round(float(held.mean(axis=0)[1] - c0[1]), 3)
    out["slide_inside_held"] = inside(sim)
    sim.release("left")
    sim.grip("pillow1", "right", on=False)
    sim.hold(0.5)
    out.update(slide_pinched=n, slide_case_dy_m=round(float(sim.cloth_xyz().mean(axis=0)[1] - c0[1]), 3),
               slide_pillow_dy_m=round(float(sim.body_pos()[1] - p0[1]), 3), slide_inside_before=in0,
               slide_inside_after=inside(sim), realtime_factor_case_on_pillow=round(1.0 / wall, 2))
    APP.update()
    omni.timeline.get_timeline_interface().stop()
    omni.usd.get_context().new_stage()
    APP.update()
    # pinch: the flat case lifted by the middle of its closed end, 0.9 m clear of the mattress, and held there
    sim = IsaacPillow(dict(cfg, task="cloth_bench"), apart=True, rgba=S.CLEAN, robot=False)
    sim.hold(0.5)
    C = sim.cloth_xyz()
    k = int(sim.case["closed"][len(sim.case["closed"]) // 2])
    sim.virtual = {"left": C[k].copy()}
    sim.grab("left", radius=0.03, max_pts=3)
    sim.move_virtual({"left": C[k] + [0, 0, 0.9]}, 1.5)
    sim.hold(1.5)
    Y = sim.cloth_xyz()
    op = [int(i) for i in sim.case["top_edge"]]
    V = sim.cloth.get_nodal_velocities().numpy()[0]
    out.update(pinch_hand_z_m=round(float(sim.virtual["left"][2]), 3),
               pinch_opening_below_hand_m=round(float(sim.virtual["left"][2] - Y[op, 2].mean()), 3),
               pinch_opening_above_mattress_m=round(float(Y[op, 2].mean() - S.MATTRESS_TOP), 3),
               pinch_length_m=round(float(np.linalg.norm(Y[op].mean(axis=0) - Y[k])), 3),
               pinch_max_speed_m_s=round(float(np.linalg.norm(V, axis=1).max()), 3),
               pinch_finite=bool(np.isfinite(Y).all()))
    out["vram_mib"] = vram_mib()
    out["startup_s"] = STARTUP_S
    return out


def probe(cfg: dict) -> dict:
    """Can a hand hold case vertices? (diagnostic) 1) writing node positions every step; 2) a vertex attachment
    (OmniPhysicsVtxXformAttachment) to a kinematic body, made while the simulation runs, the body moved up."""
    import scene as S
    sim = IsaacPillow(dict(cfg, task="probe"), apart=True, rgba=S.CLEAN, robot=False)
    sim.hold(1.0)
    out = {"type": "summary", "probe": True}
    stage = _stage()
    X = sim._nodes()
    k = int(sim.case["closed"][len(sim.case["closed"]) // 2])
    pin = sim.pins["left"]

    def move(v):
        pin.set_world_poses(positions=np.asarray(v)[None])
        pin.set_velocities(np.zeros((1, 3)), np.zeros((1, 3)))
    move(X[k])
    SimulationManager.step(steps=1)
    a = stage.DefinePrim("/World/case1/pinch_probe", "OmniPhysicsVtxXformAttachment")
    a.CreateRelationship("omniphysics:src0").SetTargets([Sdf.Path("/World/case1")])
    a.CreateRelationship("omniphysics:src1").SetTargets([Sdf.Path("/World/pinch_left")])
    a.CreateAttribute("omniphysics:vtxIndicesSrc0", Sdf.ValueTypeNames.IntArray).Set([k])
    a.CreateAttribute("omniphysics:localPositionsSrc1", Sdf.ValueTypeNames.Point3fArray).Set([Gf.Vec3f(0, 0, 0)])
    SimulationManager.step(steps=1)
    out["views_valid_after_attach"] = bool(sim.cloth.is_physics_tensor_entity_valid() and pin.is_physics_tensor_entity_valid())
    for i in range(1, 61):
        move(X[k] + [0, 0, 0.3 * i / 60])
        SimulationManager.step(steps=1)
    SimulationManager.step(steps=60)
    Y = sim._nodes()
    out["attached_vertex_dz"] = round(float(Y[k, 2] - X[k, 2]), 4)
    out["cloth_max_dz"] = round(float((Y - X)[:, 2].max()), 4)
    out["pin_dz"] = round(float(pin.get_world_poses()[0].numpy()[0][2] - X[k, 2]), 4)
    a.CreateAttribute("omniphysics:attachmentEnabled", Sdf.ValueTypeNames.Bool).Set(False)
    SimulationManager.step(steps=90)
    out["after_disable_vertex_dz"] = round(float(sim._nodes()[k, 2] - X[k, 2]), 4)
    stage.RemovePrim("/World/case1/pinch_probe")
    SimulationManager.step(steps=2)
    out["views_valid_after_remove"] = bool(sim.cloth.is_physics_tensor_entity_valid())
    # node writes, for comparison: vertex k set 0.3 m up every step for 60 steps
    X = sim._nodes()
    for _ in range(60):
        Y = sim._nodes()
        Y[k] = X[k] + [0, 0, 0.3]
        sim.cloth.set_nodal_positions(Y[None])
        SimulationManager.step(steps=1)
    out["written_vertex_dz"] = round(float(sim._nodes()[k, 2] - X[k, 2]), 4)
    return out


def main():
    cfg = {"task": "pillow_off", "robot": "h2", "fps": 25.0, "rate": True, "judge": "never", **CFG}
    if cfg.get("smoke"):
        emit(smoke())
        return
    if cfg.get("probe"):
        emit(probe(cfg))
        return
    if cfg.get("cloth_bench"):
        emit(cloth_bench(cfg))
        return
    if cfg["task"] not in ("pillow_off", "pillow_on") or cfg["robot"] != "h2":
        raise SystemExit("isaac: robot h2, task pillow_off or pillow_on")
    out = (run_off if cfg["task"] == "pillow_off" else run_on)(cfg)
    if cfg.get("rate", True):
        import judge
        emit({"type": "rating", **judge.rate(cfg["task"], out, [], mode="never")})


if __name__ == "__main__":
    code = 0
    try:
        main()
    except BaseException as e:  # noqa: BLE001 - the backend shows the error with the run
        import traceback
        traceback.print_exc()
        emit({"type": "summary", "error": f"{type(e).__name__}: {e}"[:300], "engine": "isaac", "fell": False})
        code = 1
    finally:
        W._OUT.close()
        _JSON.flush()
        os._exit(code)          # Kit's own shutdown takes long and can hang headless; the stream is complete
