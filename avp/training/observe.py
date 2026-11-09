"""What a policy sees and what it commands: state and action vectors, from a live simulation or from a recording, the same function for both. Simulation only.

State (observation.state): privileged true state, every position in the robot's yaw frame (x ahead, y left, origin under the base, z up from the floor). A real robot reads none of the things'
positions like this; the scripted player and the policy both do. Names in `state_names(task)`:
    base.z, gravity in the pelvis frame (3), base velocity (vx, vy in the yaw frame; wz), where the base is against where the task starts it (x, y, yaw sine, cosine)
    arm joints (14), waist (3)
    grasp point of each hand (6), what each hand holds (2: 1 if anything of the task's), how closed each hand has been told to be (2)
    per thing in the task (props that move, `things`): position (3), held (1). Crumbs, not one by one: the share still in the region, where the rest are on average, and how far they spread (8). One by one they're 32 numbers
        that are different in every attempt and say little about what to do next, and a net fits them: wipe_counter's policy, seeing each crumb, failed every held-out attempt (0/50) at training L1 0.06, validation 0.17, and stalled in the one traced
    the sheet, if there is one: mean position of its vertices, of its nearest row, share off the region (7)
    the target region's centre (3) and half sizes (3)
    t / task seconds (1)

Action (action), at 10 Hz, what enters G1Mirror.step through PolicyInput. Per hand (left, right): wrist target position in Mapper's frame (3), first two columns of its rotation (6), closed 0..1 (1).
Then crouch (1) and base velocity command vx, vy, wz (3). 24 numbers.
"""

from __future__ import annotations

import numpy as np

SIDES = ("left", "right")
ACTION_DIM = 24
CLOSED_DIMS = (9, 19)       # in the action: 0 or 1, what a pinch is
FPS = 10
EVERY = 5       # ticks of 50 Hz per row
SIXD = ("r00", "r10", "r20", "r01", "r11", "r21")


CRUMBS = ("crumb", "tcrumb")


def is_crumb(name: str) -> bool:
    return name.rstrip("0123456789") in CRUMBS


def things_of(task: dict) -> list[str]:
    return [p["name"] for p in task["props"] if not p["fixed"] and not is_crumb(p["name"])]


def crumbs_of(task: dict) -> list[str]:
    return [p["name"] for p in task["props"] if not p["fixed"] and is_crumb(p["name"])]


def has_sheet(task: dict) -> bool:
    return "sheet" in task.get("cloth", ())


def first_region(task: dict) -> dict:
    s = task["success"]
    return s["of"][0]["region"] if s["type"] == "all" else s["region"]


def state_names(task: dict) -> list[str]:
    names = ["base.z", "gravity.x", "gravity.y", "gravity.z", "vel.x", "vel.y", "vel.wz", "stand.x", "stand.y", "stand.syaw", "stand.cyaw"]
    from g1arms import ARM
    names += [f"{s}_{j}" for s in SIDES for j in ARM] + ["waist_yaw", "waist_roll", "waist_pitch"]
    names += [f"grasp.{s}.{a}" for s in SIDES for a in "xyz"] + [f"holding.{s}" for s in SIDES] + [f"closed.{s}" for s in SIDES]
    for t in things_of(task):
        names += [f"{t}.{a}" for a in "xyz"] + [f"{t}.held"]
    if crumbs_of(task):
        names += ["crumbs.left"] + [f"crumbs.mean.{a}" for a in "xyz"] + ["crumbs.min.x", "crumbs.min.y", "crumbs.max.x", "crumbs.max.y"]
    if has_sheet(task):
        names += [f"sheet.mean.{a}" for a in "xyz"] + [f"sheet.near.{a}" for a in "xyz"] + ["sheet.off"]
    names += [f"region.c{a}" for a in "xyz"] + [f"region.h{a}" for a in "xyz"] + ["t_frac"]
    return names


def action_names() -> list[str]:
    out = []
    for s in SIDES:
        out += [f"{s}.wrist.{a}" for a in "xyz"] + [f"{s}.wrist.{a}" for a in SIXD] + [f"{s}.closed"]
    return out + ["crouch", "cmd.vx", "cmd.vy", "cmd.wz"]


class Observer:
    """Fixed indices for one model and task, then state(d, holding, t) as fast as it can be."""

    def __init__(self, m, task: dict, home):
        import mujoco
        self.m, self.task = m, task
        self.home = np.asarray(home, float)
        jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)  # noqa: E731
        root = jid("floating_base_joint")
        self.root_q, self.root_v = m.jnt_qposadr[root], m.jnt_dofadr[root]
        from g1 import MOTORS
        self.arm_q = np.array([m.jnt_qposadr[jid(n + "_joint")] for n in MOTORS[15:]])
        self.waist_q = np.array([m.jnt_qposadr[jid(n + "_joint")] for n in MOTORS[12:15]])
        self.site = {s: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"{s}_grasp") for s in SIDES}
        self.things = [(t, m.body(t).id) for t in things_of(task)]
        self.crumbs = np.array([m.body(t).id for t in crumbs_of(task)], int)
        self.sheet = None
        if has_sheet(task):
            f = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, "sheet")
            n = m.flex_vertnum[f]
            self.sheet = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"sheet_{k}") for k in range(n)])
        r = first_region(task)
        self.region_c, self.region_h = np.array(r["center"], float), np.array(r["half"], float)
        self.seconds = float(task["seconds"])
        self.dim = len(state_names(task))

    def state(self, d, holding: dict, t: float, closed: dict) -> np.ndarray:
        q, v = self.root_q, self.root_v
        base = d.qpos[q:q + 3]
        w, x, y, z = d.qpos[q + 3:q + 7]
        yaw = float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
        c, s = np.cos(yaw), np.sin(yaw)
        Rt = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]])
        grav = np.array([2 * (x * z - w * y) * -1, 2 * (y * z + w * x) * -1, -(1 - 2 * (x * x + y * y))])
        vw = d.qvel[v:v + 2]
        vb = np.array([c * vw[0] + s * vw[1], -s * vw[0] + c * vw[1]])
        h = self.home
        ch, sh = np.cos(h[2]), np.sin(h[2])
        dx, dy = base[0] - h[0], base[1] - h[1]
        dyaw = yaw - h[2]
        row = [[base[2]], grav, vb, [d.qvel[v + 5]], [ch * dx + sh * dy, -sh * dx + ch * dy, np.sin(dyaw), np.cos(dyaw)], d.qpos[self.arm_q], d.qpos[self.waist_q]]
        rel = lambda p: Rt @ (p - [base[0], base[1], 0.0])  # noqa: E731
        for side in SIDES:
            row.append(rel(d.site_xpos[self.site[side]]))
        row.append([float(holding.get(side) not in (None, "nothing")) for side in SIDES])
        row.append([float(closed.get(side, 0.0)) for side in SIDES])
        held = set(holding.values())
        for name, b in self.things:
            row.append(rel(d.xpos[b]))
            row.append([float(name in held)])
        if len(self.crumbs):
            p = d.xpos[self.crumbs]
            on = p[(np.abs(p - self.region_c) <= self.region_h).all(axis=1)]
            local = (Rt @ (on - [base[0], base[1], 0.0]).T).T if len(on) else np.zeros((1, 3))
            row += [[len(on) / len(p)], local.mean(0), local[:, :2].min(0), local[:, :2].max(0)]
        if self.sheet is not None:
            p = d.xpos[self.sheet]
            mean = p.mean(0)
            near = p[np.argsort(np.linalg.norm(p[:, :2] - base[:2], axis=1))[:12]].mean(0)
            off = float((np.abs(p - self.region_c) > self.region_h).any(axis=1).mean())
            row += [rel(mean), rel(near), [off]]
        row += [rel(self.region_c), self.region_h, [min(1.0, t / self.seconds)]]
        return np.concatenate(row).astype(np.float32)


def quat_to_mat(q) -> np.ndarray:
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def sixd_to_mat(a: np.ndarray) -> np.ndarray:
    """Gram-Schmidt on two columns."""
    x = a[:3] / max(float(np.linalg.norm(a[:3])), 1e-6)
    y = a[3:6] - x * float(x @ a[3:6])
    y = y / max(float(np.linalg.norm(y)), 1e-6)
    return np.column_stack([x, y, np.cross(x, y)])


def action_from_targets(wrists, closed, crouch, cmd) -> np.ndarray:
    """wrists: side -> (pos, 3x3)."""
    out = []
    for s in SIDES:
        p, R = wrists[s]
        out += [*p, *R[:, 0], *R[:, 1], closed[s]]
    return np.array([*out, crouch, *cmd], np.float32)


def targets_from_action(a: np.ndarray):
    wrists, closed = {}, {}
    for i, s in enumerate(SIDES):
        k = 10 * i
        wrists[s] = (a[k:k + 3].astype(np.float64), sixd_to_mat(a[k + 3:k + 9].astype(np.float64)))
        closed[s] = float(np.clip(a[k + 9], 0, 1))
    return wrists, closed, max(0.0, float(a[20])), a[21:24].astype(np.float64)


def from_recording(rec) -> tuple[np.ndarray, np.ndarray]:
    """(state, action) at 10 Hz from a recording alone: its qpos, qvel and the columns, the model only for kinematics."""
    import mujoco
    import recording as R
    task = rec.meta["task_spec"]
    m = R.model_of(rec.meta)
    d = mujoco.MjData(m)
    obs = Observer(m, task, rec.meta["home"])
    # after a takeover only what the player did is a demonstration: until then a policy had the robot
    first = int(float(rec.meta["result"].get("takeover_s", 0.0)) / 0.02)
    first += (-first) % EVERY
    rows = range(first, len(rec.frames), EVERY)
    if not len(rows):       # the policy passed before anyone took over: no demonstration in it
        return np.zeros((0, obs.dim), np.float32), np.zeros((0, ACTION_DIM), np.float32)
    t = rec.col("t")
    closed = {s: rec.col(f"closed.{s}") for s in SIDES}
    cr = rec.col("crouch")
    cmd = rec.block("base_cmd")
    wt = {s: rec.block(f"wrist_target.{s}.") for s in SIDES}
    S, A = [], []
    for i in rows:
        d.qpos[:], d.qvel[:] = rec.qpos(i), rec.qvel(i)
        mujoco.mj_kinematics(m, d)
        S.append(obs.state(d, rec.holding(i), float(t[i]), {s: float(closed[s][i]) for s in SIDES}))
        wrists = {s: (wt[s][i, :3], quat_to_mat(wt[s][i, 3:7])) for s in SIDES}
        A.append(action_from_targets(wrists, {s: closed[s][i] for s in SIDES}, cr[i], cmd[i]))
    return np.stack(S), np.stack(A)
