"""System 2 + System 1 autonomous evaluator for the full-body walking Unitree G1 (extending sim/teleop/planner.py from
floating mocap hands to the dynamic GR00T-balanced G1 across apartment chores and unseen floorplans).

Every CHECK_S seconds, System 2 inspects:
  1) the G1's own ego head-camera RGB frame (mounted on torso_link at the D435i head position, pitched 24 deg down),
  2) proprioceptive & tactile/grip telemetry (held state, grip force/torque load, pelvis tilt, wrist travel, ego-image delta),
and chooses whether the goal is done, whether to keep running the learned System 1 neural policy (.pt), which skill policy
to invoke next in a multi-task apartment sequence, or whether to trigger generic `recover_stance` when a grasp slips or stalls.

No task-specific motion script ever runs here: all manipulation and walking come from learned neural checkpoints (`train_bc.Policy`),
with only a generic task-agnostic `recover_stance` (open hands, retract wrists to ready pose, reset policy chunk history).

    # Multi-try closed-loop autonomy under full realism (sensor watchdog or live VLM):
    R1AI_REALISM=all sim/household/.venv/bin/python avp/training/autonomy_eval.py \\
        --policies ~/.cache/r1ai/avp_training/hotel_v4/pol1 --tasks wipe_counter,rubbish_to_bin,laundry_to_basket \\
        --seeds 9000:9020 --supervisor watchdog --out ~/.cache/r1ai/avp_training/hotel_v4/autonomy_eval

    # Live VLM System-2 planner over learned System-1 G1 policies:
    R1AI_REALISM=all sim/household/.venv/bin/python avp/training/autonomy_eval.py \\
        --policies ~/.cache/r1ai/avp_training/hotel_v4/pol1 --tasks rubbish_to_bin --seeds 9000:9003 \\
        --supervisor vlm --model google/gemini-2.5-flash --out ~/.cache/r1ai/avp_training/hotel_v4/vlm_eval
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import multiprocessing as mp
import os
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("R1AI_G1_POLICY", "groot")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

CHECK_S = 3.5
EGO_SIZE = 320


def openrouter_key() -> str | None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    try:
        from r1ai.jev import openrouter_key as k
        return k()
    except Exception:
        return os.environ.get("OPENROUTER_API_KEY")


_ego_cache: dict = {}


def get_ego_camera(m: mujoco.MjModel, size: int) -> EgoCamera:
    key = (id(m), size)
    if key not in _ego_cache:
        _ego_cache[key] = EgoCamera(m, size=size)
    return _ego_cache[key]


def encode_png(rgb: np.ndarray) -> bytes:
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return buf.getvalue()


def ask_vlm(model: str, key: str, prompt: str, rgb: np.ndarray) -> dict:
    png = encode_png(rgb)
    body = {
        "model": model,
        "temperature": 0,
        "response_format": {"type": "json_object"},
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}},
            ],
        }],
    }
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=45) as r:
        out = json.loads(r.read())
    text = out["choices"][0]["message"]["content"]
    text = text[text.find("{"):text.rfind("}") + 1]
    return {**json.loads(text), "_usage": out.get("usage", {})}


class EgoCamera:
    """G1 head-mounted RGB camera (D435i geometry on torso_link: 0.38 m above waist, pitched 24 deg downward)."""

    def __init__(self, m: mujoco.MjModel, size: int = EGO_SIZE):
        self.m = m
        self.renderer = mujoco.Renderer(m, size, size)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        torso = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self.anchor_id = torso if torso >= 0 else mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")

    def render(self, d: mujoco.MjData, yaw: float) -> np.ndarray:
        pos = d.xpos[self.anchor_id]
        R = d.xmat[self.anchor_id].reshape(3, 3)
        eye = pos + R @ np.array([0.06, 0.0, 0.36])
        forward = R @ np.array([math.cos(0.42), 0.0, -math.sin(0.42)])
        lookat = eye + forward * 0.85
        self.cam.lookat[:] = lookat
        self.cam.distance = 0.85
        self.cam.azimuth = math.degrees(math.atan2(forward[1], forward[0]))
        self.cam.elevation = math.degrees(math.asin(np.clip(forward[2], -0.99, 0.99)))
        self.renderer.update_scene(d, self.cam)
        return self.renderer.render().copy()

    def close(self):
        self.renderer.close()


class AutonomousSupervisorDriver:
    """System 2 supervisor over System 1 learned neural policy (`train_bc.Policy`), with ego head-camera & stall/slip recovery."""
    source = "policy"
    wait_for_time = True

    def __init__(self, mirror, skills: dict, active_skill: str, supervisor: str = "watchdog", vlm_model: str = "google/gemini-2.5-flash", vlm_key: str | None = None):
        import observe as O
        import person as P
        import scene as Sc
        self.O, self.P, self.Sc = O, P, Sc
        self.m = mirror
        self.obs = O.Observer(mirror.m, mirror.task, mirror.home)
        self.pi = Sc.PolicyInput(mirror)
        self.skills = skills
        self.active_skill = active_skill
        for pol in self.skills.values():
            pol.reset()
        self.supervisor = supervisor
        self.vlm_model = vlm_model
        self.vlm_key = vlm_key
        self.ego = get_ego_camera(mirror.m, EGO_SIZE if supervisor == "vlm" else 128)
        self.ticks = 0
        self.done = False
        self.events = []
        self.recover_ticks = 0
        self.recover_count = 0
        self.next_check_t = CHECK_S
        self.prev_snap = None
        self.stall_streak = 0
        self.history = []
        g = mirror.map.g
        self.rest_wrists = {s: Sc.rest_wrist(s, g) for s in Sc.SIDES}
        self.ready_wrists = {
            "left": (np.array([0.18, 0.20, g.robot_shoulder_z - 0.12]), P.tilt_down(P.PALM_DOWN["left"], 0.3)),
            "right": (np.array([0.18, -0.20, g.robot_shoulder_z - 0.12]), P.tilt_down(P.PALM_DOWN["right"], 0.3)),
        }
        self.pi.set(self.rest_wrists, {s: 0.0 for s in Sc.SIDES}, 0.0, [0.0, 0.0, 0.0])

    def _snapshot(self, img: np.ndarray) -> dict:
        base, yaw = self.m.base()
        return {
            "t": round(self.m.t, 2),
            "base": base.copy(),
            "yaw": yaw,
            "grasp": {s: self.m.grasp(s) for s in self.Sc.SIDES},
            "holding": {s: self.m.hands.holding.get(s) for s in self.Sc.SIDES},
            "lost": int(getattr(self.m.hands, "lost", 0)),
            "slips": int(getattr(self.m.hands, "slips", 0)),
            "img": img,
        }

    def _telemetry_str(self, snap: dict) -> str:
        parts = []
        for s in self.Sc.SIDES:
            h = snap["holding"][s]
            parts.append(f"{s}: {'holding ' + h if h not in (None, 'nothing') else 'empty'}")
        parts.append(f"pelvis_tilt={self.m.max_tilt:.1f}deg, slips={snap['slips']}, lost_grips={snap['lost']}")
        return "; ".join(parts)

    def _trigger_recovery(self, why: str):
        self.recover_ticks = int(1.4 / 0.02)     # 1.4 s generic open-and-retract reset, then re-engage neural policy
        self.recover_count += 1
        self.stall_streak = 0
        self.skills[self.active_skill].reset()
        self.events.append((round(self.m.t, 2), "recover_stance", why, self.recover_count))

    def _supervise(self):
        _, yaw = self.m.base()
        img = self.ego.render(self.m.d, yaw)
        snap = self._snapshot(img)
        if self.prev_snap is not None:
            hand_move = max(float(np.linalg.norm(snap["grasp"][s] - self.prev_snap["grasp"][s])) for s in self.Sc.SIDES)
            base_move = float(np.linalg.norm(snap["base"][:2] - self.prev_snap["base"][:2]))
            img_diff = float(np.abs(img.astype(np.int16) - self.prev_snap["img"].astype(np.int16)).mean())
            lost_new = snap["lost"] > self.prev_snap["lost"]
            stalled = hand_move < 0.035 and base_move < 0.03 and img_diff < 2.5
            if stalled:
                self.stall_streak += 1
            else:
                self.stall_streak = 0

            if self.supervisor == "vlm" and self.vlm_key:
                prompt = (
                    f"You are the System-2 supervisor of an autonomous Unitree G1 humanoid robot.\n"
                    f"Goal: {self.m.task['title']}.\n"
                    f"Ego head-camera image attached. Telemetry (t={snap['t']:.1f}s): {self._telemetry_str(snap)}.\n"
                    f"Since {CHECK_S:.1f}s ago: max hand move {hand_move*100:.1f} cm, base move {base_move*100:.1f} cm, "
                    f"camera pixel delta {img_diff:.1f}, new lost grip={lost_new}.\n"
                    f"Available actions: keep '{self.active_skill}' (learned visuomotor policy) or 'recover_stance' "
                    f"(open hands & retract to ready pose if stuck or dropped).\n"
                    f'Reply strictly in JSON: {{"assessment": "<1 sentence>", "action": "{self.active_skill}"|"recover_stance", "reason": "<1 sentence>"}}'
                )
                try:
                    verdict = ask_vlm(self.vlm_model, self.vlm_key, prompt, img)
                    self.history.append({"t": snap["t"], **verdict})
                    self.events.append((snap["t"], "vlm", verdict.get("action"), verdict.get("assessment", "")[:90]))
                    if verdict.get("action") == "recover_stance" and self.recover_count < 4:
                        self._trigger_recovery("vlm:" + str(verdict.get("reason", ""))[:60])
                except Exception as e:  # noqa: BLE001
                    self.events.append((snap["t"], "vlm_err", str(e)[:80]))
                    if (lost_new or self.stall_streak >= 2) and self.recover_count < 4:
                        self._trigger_recovery("fallback_watchdog")
            else:
                # Sensor-only progress & slip watchdog (uses ONLY proprioception, grip-loss counter & ego-camera pixel delta)
                if lost_new and self.recover_count < 4:
                    self._trigger_recovery("lost_grip")
                elif self.stall_streak >= 2 and self.recover_count < 4:
                    self._trigger_recovery(f"stalled(move={hand_move*100:.1f}cm,img={img_diff:.1f})")
        self.prev_snap = snap

    def next_input(self):
        if self.recover_ticks > 0:
            # Generic recovery: first 0.5 s open hands & lift slightly, remaining 0.9 s retract to ready pose, step slightly back if pressed against furniture
            self.recover_ticks -= 1
            cmd = [-0.08, 0.0, 0.0] if self.recover_ticks > 45 else [0.0, 0.0, 0.0]
            self.pi.set(self.ready_wrists, {"left": 0.0, "right": 0.0}, 0.0, cmd)
            if self.recover_ticks == 0:
                self.next_check_t = self.m.t + CHECK_S
            self.ticks += 1
            return self.pi.HEAD, self.pi.NO_HANDS

        if self.m.t >= self.next_check_t:
            self.next_check_t = self.m.t + CHECK_S
            self._supervise()
            if self.recover_ticks > 0:
                self.ticks += 1
                return self.pi.HEAD, self.pi.NO_HANDS

        if self.ticks % self.O.EVERY == 0:
            pol = self.skills[self.active_skill]
            s = self.obs.state(self.m.d, self.m.hands.holding, self.m.t % self.m.task["seconds"], self.pi.closed)
            a = pol.act(s)
            wrists, closed, crouch, cmd = self.O.targets_from_action(a)
            for side in closed:
                closed[side] = 1.0 if closed[side] > 0.5 else 0.0
            cmd = cmd.copy()
            if float(abs(cmd).max()) < 0.04:
                cmd[:] = 0.0
            self.pi.set(wrists, closed, crouch, cmd)
        self.ticks += 1
        return self.pi.HEAD, self.pi.NO_HANDS


_cached = {}


def _one(job: dict) -> dict:
    import play as PL
    import tasks as T
    import train_bc as TB
    tid = job["task"]
    task = job.get("taskdef") or T.synthetic_by_id()[tid]
    p_path = job["policy"]
    if p_path not in _cached:
        _cached[p_path] = TB.Policy(p_path)
    pol = _cached[p_path]
    holder = {}

    def make_driver(m, s):
        drv = AutonomousSupervisorDriver(m, {tid: pol}, tid, supervisor=job["supervisor"], vlm_model=job["model"], vlm_key=job.get("key"))
        holder["drv"] = drv
        return drv

    try:
        res = PL.Attempt(task, job["seed"], make_driver, f"autonomy_{job['supervisor']}").run()
        if "drv" in holder:
            res["recoveries"] = holder["drv"].recover_count
        return res
    except Exception as e:  # noqa: BLE001
        return {"task": tid, "seed": job["seed"], "who": f"autonomy_{job['supervisor']}", "success": False,
                "reason": f"error: {type(e).__name__}: {e}"[:300], "counted": 0, "total": 0, "recoveries": 0}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policies", required=True)
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--seeds", default="9000:9020")
    ap.add_argument("--supervisor", choices=["watchdog", "vlm"], default="watchdog")
    ap.add_argument("--model", default="google/gemini-2.5-flash")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import collect as C
    import evaluate as E
    import tasks as T

    key = openrouter_key() if a.supervisor == "vlm" else None
    if a.supervisor == "vlm" and not key:
        raise SystemExit("No OPENROUTER_API_KEY found for --supervisor vlm")
    ids = sorted(T.synthetic_by_id()) if a.tasks == "all" else a.tasks.split(",")
    seeds = C.parse_seeds(a.seeds)
    jobs = []
    for tid in ids:
        pt = Path(a.policies).expanduser() / f"{tid}.pt"
        if pt.exists():
            jobs += [{"task": tid, "seed": s, "policy": str(pt), "supervisor": a.supervisor, "model": a.model, "key": key} for s in seeds]
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    t0 = time.time()
    workers = min(a.workers, 2 if a.supervisor == "vlm" else a.workers)
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers) as pool, open(out / "results.jsonl", "w") as f:
        for r in pool.imap_unordered(_one, jobs, chunksize=1):
            rows.append(r)
            f.write(json.dumps(r) + "\n")
            f.flush()
            if len(rows) % max(1, len(jobs) // 10) == 0 or len(rows) == len(jobs):
                print(f"{len(rows)}/{len(jobs)} in {time.time() - t0:.0f} s", flush=True)
    txt = E.table(rows)
    recs = sum(r.get("recoveries", 0) for r in rows)
    print(txt)
    print(f"autonomous recoveries triggered: {recs} across {len(rows)} episodes")
    (out / "summary.txt").write_text(txt + f"\nautonomous recoveries: {recs}\n")


if __name__ == "__main__":
    main()
