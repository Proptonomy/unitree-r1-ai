"""The household simulation harness: one G1 in the apartment, Unitree's walking policy at 50 Hz, arm targets over it,
the cloth pinch, a video recorder and a log of what happened (falls, reach errors, where the cloth ended up).

    sim = Sim(); sim.walk_to(1.9, 1.7, heading=np.pi/2); sim.reach({"left": p, "right": q}, 1.5); ...
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import mujoco
import numpy as np

import apartment as A
import linen as L
from g1 import G1, g1_spec, hand_pose
from manip import ArmIK, Pinch, add_grasp_sites, add_pinch_constraints, add_tool_weld, grip_tool

FALL_Z = 0.5
TURN_MIN, TURN_MAX, TURN_CREEP = 0.6, 0.8, 0.1   # measured: see g1.TURN_CMD_MAX
FALL_TILT = np.radians(50)   # lying across a bed keeps the pelvis above FALL_Z: measured in strip_bed


REACH = {"g1": 0.53, "r1": 0.60}   # m, shoulder to grasp point with the arm straight (measured)
TOOL_SLIP_N = 80.0
ARMS_HOME_RAD_S = 0.8
CARRY_TILT_DEG = 7.0
TILT_REFLEX_DEG = 12.0  # body tilt at which a reach is given up and the arms come back
PRESHAPE = 0.5           # five-finger hands half closed while reaching over cloth (reach_over)
REACH_SPEED = 0.5       # m/s, mean hand speed of a reach at most (min-jerk peak about 0.94)    # body tilt under which a carried stroke may start stepping
# Smallest walking commands that move the robot at all (measured, 2 s each from standing): G1 forward 0.15 -> 0.004 m/s,
# 0.2 -> 0.155; sideways 0.15 -> 0.002, 0.2 -> 0.18. R1 forward 0.2 -> 0.004, 0.3 -> 0.27; sideways 0.3 -> 0.003,
# 0.35 -> 0.25, 0.4 -> 0.33. Below these a short move never arrived and sat out walk_to's 40 s timeout.
MIN_CMD = {"g1": (0.2, 0.22), "r1": (0.3, 0.38)}     # (forward, sideways)   # mean joint speed at most when the arms go back to the walking pose      # a held tool (pillow, sponge) is let go above this force at the hand


class Fell(RuntimeError):
    pass


class Sim:
    def __init__(self, layout: A.Layout = A.L, start=None, video: str | None = None,
                 size=(960, 540), fps: int = 25, cloths=("sheet",), tools=("sponge",), live: bool = False,
                 speed: float = 1.0, realtime: bool = False, key_callback=None, robot: str = "g1",
                 emit=None, stream_fps: float = 25.0, linen: tuple = (), arms_through_cloth: bool = True,
                 prepared: bool = True, final_prefix: str | None = None, freeze_props: bool = True,
                 dirt: bool | None = None, static_sheet: bool = False, skip_routes: bool = False,
                 solver_iters: int | None = None, params: dict | None = None, rooms: tuple | None = None,
                 trial: bool = False, hands: str = "dex3"):
        """video: mp4 path. speed: the video plays this many times faster than real time (frames are taken every
        speed/fps simulated seconds). live: a MuJoCo window shows the run as it simulates (needs `mjpython` on
        macOS); realtime: the run is held to `speed` x real time instead of running as fast as it can.
        emit: a function taking one dict per message (stream.py): the scene once, frames at stream_fps of simulated
        time, events and the summary; worker.py prints them as JSON lines for the web app (server.py)."""
        dirt = ("sponge" in tools) if dirt is None else dirt
        spec = A.build(layout, sheet="sheet" in cloths, linen=linen, dirt=dirt, rooms=rooms)
        if freeze_props:
            _freeze_props(spec, keep=tuple(tools) + ("pillow", "crumb", "dirt"))
        if static_sheet:
            _static_sheet(spec, layout)
        self.linen = linen
        cloths = tuple(cloths) + tuple(c for kind in linen for c in L.CLOTHS[kind])
        self.robot = robot
        if robot == "r1":
            from r1 import R1, r1_spec   # Unitree R1 EDU with the G1's hands, Unitree's 816 arm-SDK net (r1.py)
            g, Robot = r1_spec(), R1
            if (params or {}).get("r1_air"):
                import r1air             # the AIR's arms with a hand bolted on: no wrist, no waist in reach (r1air.py)
                r1air.spec(g, params)
        elif robot == "g1":
            g, Robot = g1_spec(), G1
        else:
            raise ValueError(f"robot: g1 or r1, not {robot!r}")
        # hands: "dex3" (Unitree Dex3-1, three fingers) | "five" (Unitree Dex5-1, five fingers: dex5.py)
        self._hand_pose, hand_kw = hand_pose, {}
        self.hands = hands
        if hands == "five":
            import dex5
            dex5.graft(g, robot)
            self._hand_pose, hand_kw = dex5.hand_pose, {"hand_joints": dex5.JOINTS}
        elif hands != "dex3":
            raise ValueError(f"hands: dex3 or five, not {hands!r}")
        add_grasp_sites(g)
        if hands == "five":
            for side in ("left", "right"):
                g.site(f"{side}_grasp").pos = dex5.GRASP[side]
        spec.worldbody.add_frame().attach_body(g.body("pelvis"), "", "")
        for c in cloths:
            n = sum(1 for b in spec.bodies if b.name.startswith(c + "_") and b.name[len(c) + 1:].isdigit())
            add_pinch_constraints(spec, c, n)
        for tool in tools:
            for side in ("left", "right"):
                add_tool_weld(spec, tool, side)
        if arms_through_cloth:
            _arms_through_cloth(spec, robot)
        mb = float((params or {}).get("mj_memory_mb", 0) or 0)
        if mb:
            # MuJoCo's arena (default 87 MB here): 5 % of pillow runs died at 26-27 thousand contacts
            # (mj_stackAlloc out of memory, batches 134-141); allocation only, the dynamics are the same
            spec.memory = int(mb * (1 << 20))
        self.m = spec.compile()
        if solver_iters:
            self.m.opt.iterations = int(solver_iters)
        self.params = dict(params or {})     # task knobs from the feedback loop (each task's PARAMS)
        self.skip_routes = skip_routes      # started in the room: the walk from the hall is skipped
        self.d = mujoco.MjData(self.m)
        # MuJoCo's own thread pool: 21-38 % faster duvet/pillow runs, bit-identical (gpu_bench/perf_bench, 4070 PC);
        # worth it only where cores are idle, so it is off unless the host sets R1AI_MJ_THREADS
        if (nth := int(os.environ.get("R1AI_MJ_THREADS", "0"))) > 0:
            mujoco.mju_threadpool(self.d, nth)
        self.layout = layout
        if robot == "r1" and self.params.get("r1_air"):
            import r1air
            r1air.model(self.m, self.params)
            self.d = mujoco.MjData(self.m)
            if (nth := int(os.environ.get("R1AI_MJ_THREADS", "0"))) > 0:
                mujoco.mju_threadpool(self.d, nth)
        self.r = Robot(self.m, **hand_kw)
        if robot == "r1" and self.params.get("r1_air"):
            r1air.robot(self.r)
        self.r.place(self.d, *(start or layout.start))
        mujoco.mj_forward(self.m, self.d)
        for kind in (linen if prepared else ()):   # the cover / cases started (cached backwards run, linen.py)
            L.apply(self.m, self.d, L.prepare(kind, layout, L.S))   # (prepare's default spec is the import-time S)
        self.ik = ArmIK(self.m, self.r)
        self.emit = emit
        self.final_prefix = final_prefix          # still frames of the bed at the end, for judge.py
        self._next_stream = 0.0
        self.stream_dt = 1.0 / stream_fps
        if emit:
            import stream
            sc = stream.scene(self.m, self.d, title=f"{robot}")
            self._moving = sc.pop("_moving")
            emit(sc)
        self.pinch = Pinch(self.m, list(cloths))
        self.dec = int(round(self.r.step_dt / self.m.opt.timestep))
        self.t = 0.0
        self.log: list[dict] = []
        self.events: list[dict] = []
        self.grip_R: dict[str, tuple] = {}
        self.tool_held: dict[str, str] = {}      # side -> tool held (force-limited, TOOL_SLIP_N or params grip_slip_n)
        self._grip_peak: dict[str, float] = {}   # side -> largest force this hold has needed (N)
        self.grip_peaks: list[float] = []        # the peak of every finished hold, for what a real hand would have to do
        self._grip_tau: dict[str, float] = {}    # side -> largest torque about the hand this hold has needed (N m)
        self.grip_taus: list[float] = []
        self._in_reflex = False
        self._shoulder = {side: mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, f"{side}_shoulder_pitch_link")
                          for side in ("left", "right")}
        self._shoulder = {k: v for k, v in self._shoulder.items() if v >= 0}
        self.on_tick: list = []          # callables run after every policy step (task-side measurements)
        self.wall0 = time.time()
        self.min_z = 9.0
        self.video = video
        self.frames = []
        self.fps = fps
        self.renderer = mujoco.Renderer(self.m, size[1], size[0]) if video else None
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.cam.distance, self.cam.elevation = 2.8, -25
        self.scene_opt = mujoco.MjvOption()
        self._next_frame = 0.0
        self.speed = max(0.1, float(speed))
        self.realtime = realtime
        self.viewer = None
        if live:
            from mujoco import viewer as mjviewer
            self.viewer = mjviewer.launch_passive(self.m, self.d, key_callback=key_callback, show_left_ui=False,
                                                  show_right_ui=False)
            self.viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            self.viewer.cam.trackbodyid = self.r.pelvis
            self.viewer.cam.distance, self.viewer.cam.elevation, self.viewer.cam.azimuth = 3.0, -25, -60
        self.caption = ""
        self.writer = None
        if video:
            import imageio.v2 as imageio
            self.writer = imageio.get_writer(video, fps=fps, codec="libx264", quality=7, macro_block_size=8)

    # ---- time -------------------------------------------------------------------------------------------------
    def tick(self):
        """One policy step (20 ms): the policy, then the PD law at the physics rate."""
        r, d = self.r, self.d
        r.policy_step(d)
        for _ in range(self.dec):
            r.apply_pd(d)
            mujoco.mj_step(self.m, d)
        self.t += r.step_dt
        for fn in self.on_tick:
            fn(self)
        for side, f in self.pinch.slip(d):
            self.event("slipped", side=side, force_n=f, still_held=len(self.pinch.held[side]))
        for side, tool in list(self.tool_held.items()):
            f = self._eq_force(f"grip_{side}_{tool}")
            self._grip_peak[side] = max(self._grip_peak.get(side, 0.0), f)
            tq = self._grip_torque(side, tool)
            self._grip_tau[side] = max(self._grip_tau.get(side, 0.0), tq)
            if f > float(self.params.get("grip_slip_n", TOOL_SLIP_N)) or tq > float(self.params.get("grip_slip_nm", 1e9)):
                # a hand cannot hold on with unlimited force: welded to a pillow lying on the mattress, the arm
                # pushed against the bed itself and the G1 fell (measured); let go like a real grip would
                self.grip(tool, side, on=False)
                self.event("tool slipped", side=side, tool=tool, force_n=round(f, 1))
        z = float(r.base_pos(d)[2])
        self.min_z = min(self.min_z, z)
        bad = [w for w in (mujoco.mjtWarning.mjWARN_BADQACC, mujoco.mjtWarning.mjWARN_BADCTRL,
                           mujoco.mjtWarning.mjWARN_BADQPOS, mujoco.mjtWarning.mjWARN_BADQVEL)
               if d.warning[w].number > 0]
        if bad or not np.isfinite(d.qpos).all():
            # MuJoCo resets the whole state when it goes unstable; carrying on would teleport the robot
            self.event("unstable", warning=[mujoco.mjtWarning(w).name for w in bad])
            raise Fell(f"simulation went unstable at t={self.t:.2f}")
        tilt = self.tilt()
        if z < FALL_Z or tilt > FALL_TILT:
            self.event("fell", z=z, tilt_deg=float(np.degrees(tilt)))
            self._frame(force=True)
            raise Fell(f"pelvis at {z:.2f} m, tilted {np.degrees(tilt):.0f} deg at t={self.t:.2f}")
        self._frame()
        if self.emit and self.t >= self._next_stream:
            import stream
            self._next_stream += self.stream_dt
            self.emit(stream.frame(self.m, d, self._moving, self.t, self.caption))
        if self.viewer is not None:
            if not self.viewer.is_running():
                raise KeyboardInterrupt("viewer closed")
            self.viewer.sync()
        if self.realtime:
            lag = self.t / self.speed - (time.time() - self.wall0)
            if lag > 0:
                time.sleep(lag)

    def walk_route(self, route, tol: float = 0.15):
        """Walk a layout route (hall -> room), unless the run started in the room (skip_routes)."""
        if self.skip_routes:
            return
        for wx, wy in route:
            self.walk_to(wx, wy, tol=tol)

    def tilt(self) -> float:
        """Angle between the pelvis's up axis and the world's up, radians."""
        w, x, y, z = self.r.base_quat(self.d)
        return float(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1)))

    def hold(self, sec: float):
        self.r.cmd = np.zeros(3)
        for _ in range(int(round(sec / self.r.step_dt))):
            self.tick()

    def event(self, what: str, **kw):
        e = {"t": round(self.t, 2), "event": what, **{k: (round(v, 3) if isinstance(v, float) else v)
                                                       for k, v in kw.items()}}
        self.events.append(e)
        if self.emit:
            self.emit({"type": "event", **e})
        else:
            print(json.dumps(e), flush=True)

    # ---- walking ----------------------------------------------------------------------------------------------
    def walk_to(self, x: float, y: float, heading: float | None = None, tol: float = 0.08, timeout: float = 40.0,
                vmax: float = 0.8, backwards: bool = False):
        """Velocity commands to the policy, like a person on the remote: turn toward the goal, walk, face `heading`."""
        r, d = self.r, self.d
        self.release_waist()     # a waist bent by a reach and held while walking tips the G1 over (strip_bed)
        t0 = self.t
        best, best_t = 9.0, self.t
        while self.t - t0 < timeout:
            p = r.base_pos(d)[:2]
            yaw = r.yaw(d)
            dx, dy = x - p[0], y - p[1]
            dist = float(np.hypot(dx, dy))
            if dist < tol:
                break
            if dist < best - 0.01:
                best, best_t = dist, self.t
            elif dist < 0.2 and self.t - best_t > 3.0:
                break        # close and no longer getting closer: good enough (it used to sit out the 40 s timeout)
            # goal in the body frame
            c, s = np.cos(-yaw), np.sin(-yaw)
            bx, by = c * dx - s * dy, s * dx + c * dy
            want = np.arctan2(dy, dx) + (np.pi if backwards else 0.0)
            err = _wrap(want - yaw) if dist > 0.4 else 0.0
            vx = np.clip(bx * 1.5, -0.4, vmax)
            if dist > tol and abs(vx) < MIN_CMD.get(self.robot, (0.15, 0.25))[0] and abs(bx) > tol / 2:
                vx = MIN_CMD.get(self.robot, (0.15, 0.25))[0] * np.sign(bx)
            vy = np.clip(by * 1.2, -0.3, 0.3)
            fmin, smin = MIN_CMD.get(self.robot, (0.15, 0.25))
            if abs(by) > tol / 2 and abs(vy) < smin:
                vy = smin * np.sign(by)   # (a short sideways move never arrived: 50 s per duvet stroke position)
            if abs(err) > 0.6:
                vx = TURN_CREEP
            r.cmd = np.array([vx, vy, _turn_cmd(err)])
            self.tick()
        if heading is not None:
            self.turn_to(heading)
            self.step_to(x, y, tol)      # turning in place drifts (0.1-0.4 m): step back onto the spot
        r.cmd = np.zeros(3)
        self.hold(0.6)
        p = r.base_pos(d)
        self.event("walked", to=[round(x, 2), round(y, 2)], at=[round(float(p[0]), 2), round(float(p[1]), 2)],
                   yaw=round(r.yaw(d), 2))

    def carry_stroke(self, hands, delta, sec: float = 3.0, speed: float | None = None, waist: bool | None = None):
        """Move the hands holding cloth along a straight world path `delta` while side-stepping the same way: the IK
        follows the path every step, so the held cloth travels the whole way (with the arms fixed and only the legs
        stepping, the held points travelled 10-16 cm of a 0.4-0.5 m step: measured)."""
        delta = np.asarray(delta, dtype=float)
        if speed is None:
            # step as fast as the hands travel, but never slower than 0.25: at the old fixed 0.2 the G1 did not
            # step at all (the walking net's dead zone) and the hand ended 0.3 m short of a 0.35 m stroke (measured)
            speed = float(np.clip(1.15 * np.linalg.norm(delta[:2]) / max(sec, 0.1), 0.2, 0.45))
        yaw = self.r.yaw(self.d)
        fwd = np.array([np.cos(yaw), np.sin(yaw)])
        left = np.array([-np.sin(yaw), np.cos(yaw)])
        u = delta[:2] / (np.linalg.norm(delta[:2]) + 1e-9)
        walk = [float(speed * u @ fwd), float(speed * u @ left), 0.0]
        fmin, smin = MIN_CMD.get(self.robot, (0.15, 0.25))
        if 0.02 < abs(walk[0]) < fmin:
            walk[0] = fmin * np.sign(walk[0])
        if 0.02 < abs(walk[1]) < smin:
            walk[1] = smin * np.sign(walk[1])
        goals = {h: self.grasp_point(h) + delta for h in hands}
        # the G1 steps with its waist eased back to the walking pose: stepping with it bent tipped the G1 over
        # (strip_bed; and most G1 falls in the loop's sheet and duvet trials came during these strokes)
        if waist is None:
            waist = self.robot != "g1"
        # do not start stepping while the body is tipped (a long reach can lean it 10-16 deg; stepping from there
        # was a fall): hold, easing the waist, until it is back under CARRY_TILT or 2 s have passed
        t0 = self.t
        while np.degrees(self.tilt()) > CARRY_TILT_DEG and self.t - t0 < 2.0:
            self.reach({h: self.grasp_point(h) for h in hands}, 0.2, waist=False, settle=0.0)
        self.reach(goals, sec, waist=waist, walk=walk)
        self.r.cmd = np.zeros(3)

    def release_waist(self, sec: float = 0.8):
        """Ease waist joints held by an earlier reach back to the walking policy's own, arms staying put."""
        held = [i for i in self.r.waist if i in self.r.arm_override]
        if not held:
            return
        start = {i: self.r.arm_override[i] for i in held}
        own = getattr(self.r, "policy_target", self.r.target)
        n = max(1, int(round(sec / self.r.step_dt)))
        for k in range(1, n + 1):
            s = k / n
            for i in held:
                self.r.arm_override[i] = start[i] + s * (float(own[i]) - start[i])
            self.tick()
        for i in held:
            self.r.arm_override.pop(i, None)

    def step_to(self, x: float, y: float, tol: float = 0.06, timeout: float = 8.0, keep_waist: bool = False):
        """Small correction without turning: forward/back and sideways steps toward (x, y). keep_waist: leave a bent
        waist as it is (side-stepping with cloth in hand: straightening it pulled the hands back toward the body and
        undid the pull, measured); otherwise the waist is straightened first."""
        r, d = self.r, self.d
        if not keep_waist:
            self.release_waist()
        t0 = self.t
        while self.t - t0 < timeout:
            p = r.base_pos(d)[:2]
            dx, dy = x - p[0], y - p[1]
            if np.hypot(dx, dy) < tol:
                break
            yaw = r.yaw(d)
            c, s = np.cos(-yaw), np.sin(-yaw)
            bx, by = c * dx - s * dy, s * dx + c * dy
            fmin, smin = MIN_CMD.get(self.robot, (0.15, 0.25))
            vx = float(np.clip(2.0 * bx, -max(0.3, fmin), max(0.3, fmin)))
            vy = float(np.clip(2.0 * by, -max(0.3, smin), max(0.3, smin)))
            vx = vx if abs(vx) >= fmin or abs(bx) < tol / 2 else fmin * np.sign(bx)
            vy = vy if abs(vy) >= smin or abs(by) < tol / 2 else smin * np.sign(by)
            r.cmd = np.array([vx, vy, 0.0])
            self.tick()
        r.cmd = np.zeros(3)
        p = r.base_pos(d)[:2]
        if np.hypot(x - p[0], y - p[1]) >= tol:      # why it stopped short: what the robot is touching
            self.event("step short", short_m=round(float(np.hypot(x - p[0], y - p[1])), 3), touching=self.touching())

    def touching(self) -> list:
        """What the robot's body touches apart from the floor under its feet: [(robot body, other body)], unique."""
        m, d = self.m, self.d
        pel = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        root = m.body_rootid[pel]
        out = set()
        for c in d.contact[:d.ncon]:
            if c.geom1 < 0 or c.geom2 < 0:      # a cloth (flex) contact: geom -1 indexes the model's last body
                continue
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            r1, r2 = m.body_rootid[b1] == root and b1 != 0, m.body_rootid[b2] == root and b2 != 0
            if r1 == r2:
                continue
            rb, ob = (b1, b2) if r1 else (b2, b1)
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, ob) or f"body{ob}"
            if ob == 0 and "ankle" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, rb) or ""):
                continue
            out.add((mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, rb), name))
        return sorted(out)[:8]

    def turn_to(self, heading: float, tol: float = 0.05, timeout: float = 30.0):
        t0 = self.t
        while self.t - t0 < timeout:
            err = _wrap(heading - self.r.yaw(self.d))
            if abs(err) < tol:
                break
            self.r.cmd = np.array([TURN_CREEP, 0.0, _turn_cmd(err)])
            self.tick()
        self.r.cmd = np.zeros(3)

    # ---- arms and hands ---------------------------------------------------------------------------------------
    def reach(self, goals: dict, sec: float = 1.5, waist: bool = False, walk=None, settle: float = 0.3,
              keep_orient: bool = False, keep_above: float | None = None, orient: dict | None = None,
              w_rot: float = 0.3):
        """Move the hands to world points over `sec`.

        Closed loop: each policy step the hand's goal moves along a min-jerk path from where the hand is to the
        target, and the IK is solved again from the robot's current pose (the pelvis turns and sways under the
        walking policy while the arms move, so a plan made once at the start misses by 0.4 m: measured)."""
        start = {side: self.grasp_point(side) for side in goals}
        goals = {side: np.asarray(g, dtype=float) for side, g in goals.items()}
        if walk is None:          # (a carried stroke walks the shoulder along with the goal)
            goals = self._reachable(goals, waist)
            # a hand moves at most REACH_SPEED on average: a fixed-time reach swung a G1 hand 0.5 m in 0.2 s
            # (2.6 m/s) and the body tipped from 4 to 9 deg and on over (measured, loop sheet trial)
            far = max(float(np.linalg.norm(goals[s] - start[s])) for s in goals)
            sec = max(sec, far / REACH_SPEED)
        n = max(1, int(round(sec / self.r.step_dt)))
        m = int(round(settle / self.r.step_dt))
        for k in range(1, n + m + 1):
            s = min(1.0, k / n)
            s = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
            via = {side: start[side] + s * (goals[side] - start[side]) for side in goals}
            seed = dict(self.r.arm_override)
            if not waist:
                # a waist bent by an earlier reach eases back to the walking policy's own waist
                own = getattr(self.r, "policy_target", self.r.target)
                for i in self.r.waist:
                    if i in seed:
                        seed[i] += s * (float(own[i]) - seed[i])
                        if s >= 1.0:
                            del seed[i]
            # orient: side -> (axis in the grasp frame, world direction) asked for by the caller (a hand face turned to
            # push with); a held object's kept axis (keep_orient) wins for its own hand
            ori = {**(orient or {}), **{side: self.grip_R[side] for side in goals if keep_orient and side in self.grip_R}}
            ori = {side: v for side, v in ori.items() if side in goals}
            self.r.arm_override = {**seed, **self.ik.solve(self.d, via, q_arm=seed, waist=waist, orient=ori,
                                                            w_rot=w_rot, iters=12, keep_above=keep_above)}
            if walk is not None:
                self.r.cmd = np.asarray(walk, dtype=float)
            self.tick()
            if np.degrees(self.tilt()) > TILT_REFLEX_DEG and not self._in_reflex:
                # balance reflex: tipping with the arms out (pressing on the bed, a long reach), give the reach up and
                # bring the arms back; standing still at 10 deg with a hand on the mattress, the G1 went on over
                self.event("balance reflex", tilt_deg=round(float(np.degrees(self.tilt())), 1))
                self.r.cmd = np.zeros(3)
                self._in_reflex = True
                try:
                    for s in list(self.pinch.held):
                        if self.pinch.held[s]:
                            self.release(s)
                    self.arms_home(0.8)
                finally:
                    self._in_reflex = False
                break
        err = {side: float(np.linalg.norm(self.grasp_point(side) - goals[side])) for side in goals}
        self.event("reached", err_m={k: round(v, 3) for k, v in err.items()})
        return err

    def _reachable(self, goals: dict, waist: bool) -> dict:
        """Targets beyond the arm's reach are pulled in to the reachable shell around the shoulder: chasing them, the
        arm stretched out with the waist bent and the G1 fell over (most G1 falls in the loop's first 50 runs came
        right after a reach that ended 0.4-1.0 m short). Measured straight-arm reach from the shoulder: G1 0.53 m,
        R1 0.60 m; the waist adds a little."""
        out = {}
        for side, g in goals.items():
            b = self._shoulder.get(side)
            if b is None:
                out[side] = g
                continue
            s = self.d.xpos[b]
            v = g - s
            dist = float(np.linalg.norm(v))
            lim = REACH[self.robot] + 0.08 + (0.06 if waist else 0.0)   # (at 0.95x the R1 stopped 3 cm short of the sheet)
            # never pull in closer than the hand already is (a sudden pull-in is its own jolt)
            lim = max(lim, float(np.linalg.norm(self.grasp_point(side) - s)))
            if dist > lim:
                out[side] = s + v * (lim / dist)
                self.event("reach limited", side=side, short_m=round(dist - lim, 3))
            else:
                out[side] = g
        return out

    def reach_over(self, goals: dict, sec: float = 2.0, clear: float = 0.08, **kw):
        """Up, across, down: lift each hand above the higher of where it is and the goal, move over, then descend.
        A straight line from a hanging hand to a point on a counter or a mattress goes through the furniture's
        edge, and the arm then pushes the robot away (measured: the G1 backed off 1.2 m)."""
        goals = {side: np.asarray(g, dtype=float) for side, g in goals.items()}
        here = {side: self.grasp_point(side) for side in goals}
        z = {side: max(here[side][2], goals[side][2]) + clear for side in goals}
        if self.hands == "five":
            # pre-shape, as a person does before taking cloth: an open five-finger hand's fingertips reach below its
            # grasp point, jammed into the mattress on the way down and shoved the R1 0.6 m back (measured twice,
            # pillow_on); half closed they stay clear. Not for a hand already holding something.
            for side in goals:
                if side not in self.tool_held and not self.pinch.held.get(side):
                    self.r.hand_target[side] = self._hand_pose(side, PRESHAPE)
        self.reach({side: np.array([here[side][0], here[side][1], z[side]]) for side in goals}, sec * 0.3, **kw)
        self.reach({side: np.array([goals[side][0], goals[side][1], z[side]]) for side in goals}, sec * 0.45, **kw)
        return self.reach(goals, sec * 0.25, **kw)

    def _arm_idx(self, goals, waist):
        idx = [i for side in goals for i in self.r.arms[side]]
        return idx + (list(self.r.waist) if waist else [])

    def arms_home(self, sec: float = 1.2):
        """Hand the arms (and the waist) back to the policy, smoothly: min-jerk, and no joint faster than about
        0.8 rad/s on average. A fixed 0.5-1 s linear swing back from a long reach whipped the G1 over: most G1 falls
        in the loop came 0.2-2 s after letting go of the cloth, during this (measured)."""
        start = dict(self.r.arm_override)
        if not start:
            return
        own = getattr(self.r, "policy_target", self.r.target)
        far = max(abs(float(own[i]) - v) for i, v in start.items())
        sec = max(sec, far / ARMS_HOME_RAD_S)
        n = max(1, int(round(sec / self.r.step_dt)))
        for k in range(1, n + 1):
            s = k / n
            s = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
            own = getattr(self.r, "policy_target", self.r.target)
            self.r.arm_override = {i: v + s * (float(own[i]) - v) for i, v in start.items()}
            self.tick()
        self.r.arm_override = {}

    def hand(self, side: str, closed: float, sec: float = 0.4):
        self.r.hand_target[side] = self._hand_pose(side, closed)
        for _ in range(int(round(sec / self.r.step_dt))):
            self.tick()

    def grab(self, side: str, cloths=None, verts: dict | None = None, radius: float | None = None,
             max_pts: int | None = None, groups: list | None = None, box=None) -> int:
        self.hand(side, 1.0)
        kw = {k: v for k, v in (("radius", radius), ("max_pts", max_pts), ("groups", groups), ("box", box))
              if v is not None}
        n = self.pinch.close(self.d, side, cloths, verts, **kw)
        near, far = self.pinch.last_gap or (None, None)
        self.event("pinch", side=side, vertices=n, nearest_m=near, farthest_m=far,
                   **({"cloth": list(cloths)} if cloths else {}))
        return n

    def posture(self, height: float | None = None, pitch: float | None = None, ramp: float = 0.0):
        """GR00T's base-height and torso-orientation commands (G1 with R1AI_G1_POLICY=groot): crouch and lean so the
        hands get down to the bed. Other controllers ignore it. ramp: seconds to blend from the current commands
        (stepping the commands at once may make the balance policy step; the event logs where the base is after)."""
        if getattr(self.r, "kind", None) != "groot":
            return
        h0, p0 = self.r.g_height, float(self.r.g_rpy[1])
        h1 = h0 if height is None else float(np.clip(height, 0.45, 0.74))
        p1 = p0 if pitch is None else float(np.clip(pitch, -0.6, 0.6))
        n = max(1, int(round(ramp / self.r.step_dt)))
        b0 = self.r.base_pos(self.d)[:2].copy()
        for k in range(1, n + 1):
            f = k / n
            self.r.g_height, self.r.g_rpy[1] = h0 + (h1 - h0) * f, p0 + (p1 - p0) * f
            if n > 1:
                self.r.cmd = np.zeros(3)
                self.tick()
        b = self.r.base_pos(self.d)[:2]
        self.event("posture", height=round(self.r.g_height, 3), pitch=round(float(self.r.g_rpy[1]), 3),
                   base=[round(float(v), 3) for v in b], moved_m=round(float(np.linalg.norm(b - b0)), 3))

    def release(self, side: str):
        self.pinch.open(self.d, side)
        self.hand(side, 0.0)
        self.event("release", side=side)

    def _eq_force(self, name: str) -> float:
        e = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_EQUALITY, name)
        if e < 0 or not self.d.eq_active[e]:
            return 0.0
        n = self.d.nefc
        rows = (self.d.efc_type[:n] == mujoco.mjtConstraint.mjCNSTR_EQUALITY) & (self.d.efc_id[:n] == e)
        return float(np.linalg.norm(self.d.efc_force[:n][rows][:3]))

    def _grip_torque(self, side: str, tool: str) -> float:
        """The torque a hold puts on the hand, about the grasp point: the weld's own torque plus its force at the arm
        from the hand to the weld's anchor. A hand on top of a 0.7 kg pillow has to resist this as well as the force."""
        e = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_EQUALITY, f"grip_{side}_{tool}")
        if e < 0 or not self.d.eq_active[e]:
            return 0.0
        n = self.d.nefc
        rows = (self.d.efc_type[:n] == mujoco.mjtConstraint.mjCNSTR_EQUALITY) & (self.d.efc_id[:n] == e)
        v = self.d.efc_force[:n][rows]
        if v.size < 6:
            return 0.0
        b = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, tool)
        anchor = self.d.xpos[b] + self.d.xmat[b].reshape(3, 3) @ self.m.eq_data[e, 0:3]
        arm = anchor - self.grasp_point(side)
        return float(np.linalg.norm(v[3:6] * self.m.eq_data[e, 10] + np.cross(arm, v[:3])))

    def hand_gap(self, side: str, body: str) -> float:
        """Shortest distance (m) between the hand (the wrist yaw link and everything below it: palm, fingers) and a
        body's geoms; negative when they overlap. The honest test for holding a rigid thing: grip() welds at any
        distance."""
        m, d = self.m, self.d
        cache = self.__dict__.setdefault("_hand_geoms", {})
        if side not in cache:
            w = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{side}_wrist_yaw_link")

            def under(b):
                while b > 0:
                    if b == w:
                        return True
                    b = m.body_parentid[b]
                return False
            cache[side] = [g for g in range(m.ngeom) if under(m.geom_bodyid[g])]
        tb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body)
        # (the body and any section hinged to it: an articulated pillow, linen.PILLOW_LINKS)
        tg = [g for g in range(m.ngeom) if m.geom_bodyid[g] == tb or m.body_parentid[m.geom_bodyid[g]] == tb]
        ft = np.zeros(6)
        return float(min(mujoco.mj_geomDistance(m, d, g1, g2, 0.5, ft) for g1 in cache[side] for g2 in tg))

    def grip(self, tool: str, side: str, on: bool = True, at=None, torque_scale: float = 1.0):
        """Close the hand on a rigid tool and hold it (weld at the current relative pose), or let go."""
        if on:
            self.tool_held[side] = tool
        else:
            self.tool_held.pop(side, None)
        if on:
            self.hand(side, 0.7)
            # the tool's up axis in the hand frame: reach(keep_orient=True) keeps it pointing up (a flat sponge)
            Rh = self.d.site_xmat[self.pinch.site[side]].reshape(3, 3)
            Rt = self.d.xmat[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, tool)].reshape(3, 3)
            self.grip_R[side] = (Rh.T @ Rt[:, 2], np.array([0.0, 0.0, 1.0]))
        else:
            self.grip_R.pop(side, None)
        grip_tool(self.m, self.d, tool, side, on=on, at=at, torque_scale=torque_scale, soft=float(self.params.get("grip_soft", 0.0)))
        if not on:
            self.hand(side, 0.0)
        if on:
            self._grip_peak[side] = 0.0
            self.event("grip", tool=tool, side=side)
        else:
            peak = round(float(self._grip_peak.pop(side, 0.0)), 1)
            tau = round(float(self._grip_tau.pop(side, 0.0)), 2)
            self.grip_peaks.append(peak)
            self.grip_taus.append(tau)
            self.event("let go", tool=tool, side=side, peak_n=peak, peak_nm=tau)

    def bed_views(self, size=(640, 480)) -> list[bytes]:
        """Still frames of the bed for the judge (judge.py): from above and from the foot, PNG bytes."""
        import io

        from PIL import Image
        cx, cy = self.layout.bed_center
        r = mujoco.Renderer(self.m, size[1], size[0])
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        out = []
        for dist, el, az in ((3.0, -89.0, 90.0), (2.8, -38.0, 90.0)):
            cam.lookat[:] = [cx, cy - (0.0 if el < -80 else 0.2), self.layout.mattress_top]
            cam.distance, cam.elevation, cam.azimuth = dist, el, az
            r.update_scene(self.d, cam)
            buf = io.BytesIO()
            Image.fromarray(r.render()).save(buf, format="PNG")
            out.append(buf.getvalue())
        r.close()
        return out

    def site_pos(self, name: str) -> np.ndarray:
        return self.d.site_xpos[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, name)].copy()

    def body_pos(self, name: str) -> np.ndarray:
        return self.d.xpos[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, name)].copy()

    def grasp_point(self, side: str) -> np.ndarray:
        return self.d.site_xpos[self.pinch.site[side]].copy()

    # ---- cloth ------------------------------------------------------------------------------------------------
    def tint(self, flex: str, rgba):
        """Recolour a cloth: old linen grey, fresh linen blue, as in the reference images (refs.py) the judge compares
        with (a white sheet on the off-white mattress was invisible to it: measured)."""
        f = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_FLEX, flex)
        if f >= 0:
            self.m.flex_rgba[f] = rgba

    def cloth_xyz(self, name: str = "sheet") -> np.ndarray:
        f = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_FLEX, name)
        a, n = self.m.flex_vertadr[f], self.m.flex_vertnum[f]
        return self.d.flexvert_xpos[a:a + n].copy()

    def cloth_on_bed(self, name: str = "sheet") -> float:
        """Share of the cloth's vertices lying on the mattress top."""
        p = self.cloth_xyz(name)
        cx, cy = self.layout.bed_center
        bw, bl = self.layout.bed_size
        on = (np.abs(p[:, 0] - cx) < bw / 2) & (np.abs(p[:, 1] - cy) < bl / 2) & (p[:, 2] > self.layout.mattress_top - 0.02)
        return float(on.mean())

    def cloth_in_basket(self, name: str = "sheet") -> float:
        p = self.cloth_xyz(name)
        bx, by = self.layout.basket
        inside = (np.abs(p[:, 0] - bx) < 0.25) & (np.abs(p[:, 1] - by) < 0.18) & (p[:, 2] < 0.36)
        return float(inside.mean())

    # ---- video ------------------------------------------------------------------------------------------------
    def _frame(self, force: bool = False):
        if not self.renderer or (self.t < self._next_frame and not force):
            return
        self._next_frame += self.speed / self.fps
        view = getattr(self, "view", None)
        if view:      # a fixed camera (a scene's choice: at the bed the follow camera looked into the wall behind)
            self.cam.lookat[:] = view["lookat"]
            self.cam.distance, self.cam.elevation, self.cam.azimuth = view["distance"], view["elevation"], view["azimuth"]
        else:
            p = self.r.base_pos(self.d)
            # follow from behind, over the right shoulder; the azimuth eases toward the heading
            want = np.degrees(self.r.yaw(self.d)) + 30.0
            self._az = want if not hasattr(self, "_az") else self._az + 0.08 * ((want - self._az + 180) % 360 - 180)
            self.cam.azimuth = self._az
            self.cam.lookat[:] = [p[0], p[1], 0.7]
        self.renderer.update_scene(self.d, self.cam, self.scene_opt)
        img = self.renderer.render()
        if self.caption:
            fast = f"  (x{self.speed:g})" if self.speed != 1 else ""
            img = _caption(img, f"t={self.t:5.1f}s{fast}  {self.caption}")
        self.writer.append_data(img)

    def close(self, summary_path: str | None = None, **extra) -> dict:
        if self.writer:
            self.writer.close()
        if self.viewer is not None:
            self.viewer.close()
        out = {"sim_seconds": round(self.t, 2), "wall_seconds": round(time.time() - self.wall0, 1),
               "realtime_factor": round(self.t / max(1e-6, time.time() - self.wall0), 3),
               "min_pelvis_z": round(self.min_z, 3), "events": self.events, **extra}
        if self.final_prefix:
            views = []
            for i, b in enumerate(self.bed_views()):
                p = Path(f"{self.final_prefix}-view{i}.png")
                p.write_bytes(b)
                views.append(p.name)
            out["final_views"] = views
        if summary_path:
            Path(summary_path).write_text(json.dumps(out, indent=1))
        if self.emit:
            self.emit({"type": "summary", **out})
        return out


ARM_WORDS = ("shoulder", "elbow", "wrist", "hand", "rubber_hand")


def _freeze_props(spec: mujoco.MjSpec, keep: tuple):
    """Fix the apartment's loose props (plates, mugs, chairs, kettle...) where they stand, except the ones a task
    handles (`keep`: name prefixes). Resting free props were a quarter of all contacts on every step while doing
    nothing (measured: 57 free bodies, about 500 of 2230 contacts)."""
    for j in list(spec.joints):
        if j.type == mujoco.mjtJoint.mjJNT_FREE and j.parent.name and j.parent.name != "pelvis" \
                and not j.parent.name.startswith(keep):
            spec.delete(j)


def _static_sheet(spec: mujoco.MjSpec, layout: A.Layout):
    """A made bed's bottom sheet as a thin visual layer on the mattress, for tasks that only work on top of it (covers,
    cases): as cloth it was 750 of about 2200 contacts every step and did nothing (measured)."""
    bw, bl = layout.bed_size
    top = layout.mattress_top
    bed = spec.body("bed")
    kw = dict(type=mujoco.mjtGeom.mjGEOM_BOX, rgba=[0.97, 0.97, 1.0, 1.0], contype=0, conaffinity=0, group=1)
    bed.add_geom(name="sheet_top", size=[bw / 2 + 0.005, bl / 2 + 0.005, 0.002], pos=[0, 0, top + 0.001], **kw)
    for sx in (-1, 1):
        bed.add_geom(name=f"sheet_side{sx:+d}", size=[0.002, bl / 2 + 0.005, 0.1],
                     pos=[sx * (bw / 2 + 0.006), 0, top - 0.1], **kw)
    bed.add_geom(name="sheet_foot", size=[bw / 2 + 0.006, 0.002, 0.1], pos=[0, -(bl / 2 + 0.006), top - 0.1], **kw)


def _arms_through_cloth(spec: mujoco.MjSpec, robot: str):
    """The arms and hands pass through cloth; cloth moves only where a hand grips it (Pinch). They still collide
    with furniture, rigid objects and the robot's own body. Without this, the arms sweeping over the bed while
    reaching shoved the bunched cover and the pillowcases out of place before each grip, and the strokes that worked
    with bodiless hands in the bench did nothing on the robot (measured). Cloth contact groups: the sheet has
    contype 4, the duvet stack contype 2 (apartment.py, linen.py); arm geoms get contype 8, conaffinity 9."""
    for g in spec.geoms:
        b = g.parent
        name = b.name if b is not None else ""
        if (any(w in name for w in ARM_WORDS) or (BODY_THROUGH_CLOTH and _in_robot(b))) and (g.contype or g.conaffinity):
            g.contype, g.conaffinity = 8, 9


# The whole robot passes through cloth, not only the arms (it still stands on the floor and collides with furniture,
# rigid objects and itself). Standing and stepping beside the bed, its legs and body pushed the cover hanging over the
# edge, and a stroke that put the cover on in the bodiless bench (61 -> 100 % in 5) lost ground on the robot.
BODY_THROUGH_CLOTH = True


def _in_robot(b) -> bool:
    while b is not None:
        if getattr(b, "name", "") == "pelvis":
            return True
        b = getattr(b, "parent", None)
        if b is not None and getattr(b, "name", None) == "world":
            return False
    return False


def cli(run, doc: str, name: str):
    """The same command line for every task: --video/--summary default to out/<name>.*, --live, --speed."""
    import argparse
    import sys

    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", default=f"out/{name}.mp4", help="mp4 to write ('' for none)")
    ap.add_argument("--summary", default=f"out/{name}.json")
    ap.add_argument("--live", action="store_true", help="show a MuJoCo window while it runs (run with mjpython)")
    ap.add_argument("--realtime", action="store_true", help="hold the live window to --speed x real time")
    ap.add_argument("--speed", type=float, default=2.0, help="video plays this many times faster than real time")
    ap.add_argument("--robot", choices=("g1", "r1"), default="g1")
    a = ap.parse_args()
    for p in (a.video, a.summary):
        if p:
            Path(p).parent.mkdir(parents=True, exist_ok=True)
    out = run(dict(video=a.video or None, live=a.live, speed=a.speed, realtime=a.realtime, robot=a.robot), a.summary)
    sys.exit(1 if out.get("fell") else 0)


def _turn_cmd(err: float) -> float:
    """Turn command for a heading error: Unitree's G1 net ignores turn commands under about 0.5 (g1.TURN_CMD_MAX)."""
    if abs(err) < 0.03:
        return 0.0
    return float(np.sign(err) * np.clip(abs(err) * 3.0, TURN_MIN, TURN_MAX))


def _wrap(a: float) -> float:
    return float((a + np.pi) % (2 * np.pi) - np.pi)


def _caption(img: np.ndarray, text: str) -> np.ndarray:
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        return img
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 22)
    except OSError:
        font = ImageFont.load_default()
    dr.rectangle([0, 0, im.width, 34], fill=(0, 0, 0))
    dr.text((10, 6), text, fill=(255, 255, 255), font=font)
    return np.asarray(im)
