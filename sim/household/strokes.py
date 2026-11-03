"""Recorded pull strokes as hand paths the sim can follow, instead of only the min-jerk straight lines of Sim.reach.

Two sources (data/):
  - unitree_bed_strokes.json: 16 pinch-and-pull snippets of Unitree's real G1 making beds (LeRobot WBT datasets,
    docs/unitree-bed-dataset.md), 10 Hz, pelvis frame plus the base's motion. Kinds: stand_pull (one hand, feet still),
    step_pull (pinch held while stepping), bimanual_pull (both hands on the edge), pull_to_robot (Tidy_The_Bed).
  - hotel_linen_human.json: wrist strokes of hotel housekeepers (docs/hotel-linen-research.md), body frame, 10 Hz.
    Only the clean ones are used: at least 8 samples in the stroke, no jump over 0.3 m in 0.1 s (cutaways and
    tracking losses), mostly horizontal. Four of the 13 pass: T7, G5, V2, V4.
  - unitree_stroke_fit.json ("g1_fit"): the mean shape per kind over all 1,361 pinches in three of Unitree's datasets,
    with the main ways strokes differ and p10/p50/p90 of length, lift, speed, two-hand spacing (fit_strokes.py).
  - strokes_<name>.json: any new recorded strokes, each file one family the loop can pick (stroke_shape = its
    "family"). Format, positions in metres in any frame fixed during the stroke with x forward (the way the body
    faces at the grip), y left, z up; only displacements from the grip are used:
        {"family": "pillow_video", "arm_m": 0.47,      # reach of the recorded arm (scales sideways / vertical moves)
         "strokes": [{"name": "...", "kind": "pull_to_robot",   # optional; else classified from the path
                      "t": [0.0, 0.1, ...],                    # s, grip to release
                      "hand": [[x, y, z], ...],                # the gripping hand
                      "other": [[x, y, z], ...]}]}             # optional: the other hand (two-handed strokes)
    Kinds the tasks ask for: stand_pull, step_pull, bimanual_pull, pull_to_robot; a file may add its own kinds
    (stroke_rec then offers them too).

A stroke's shape is the grasp point's path from where it gripped, in a frame aligned with the pull: `along` (the
horizontal direction from grip to release), `lat` (horizontal, perpendicular, pointing the way the robot faces; for a
pull toward or away from the body, to the robot's left), `up`. Time and the along-travel are normalised to 0..1, so a
shape lays over any stroke the task asks for; the sideways and vertical excursions keep their recorded size in metres,
scaled by the robot's reach over the recording's (G1 0.53 m, a human arm 0.47 m).

    shape("g1_rec", "bimanual_pull")       # the mean shape of that kind (falls back to all of the family's strokes)
    pull(sim, hands, delta, sec, step=..)  # in a task: False when the task's stroke_shape is "line"
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

DATA = Path(__file__).parent / "data"
TAU = np.linspace(0.0, 1.0, 41)
KINDS = ("stand_pull", "step_pull", "bimanual_pull", "pull_to_robot")
ARM = {"g1_rec": 0.53, "g1_fit": 0.53, "human": 0.474}      # reach of the recorded arm (G1 measured as sim.REACH; human arm length)
MAX_EXCURSION = 0.3                         # m: sideways / vertical excursions are capped at this after scaling


def _extra_files() -> list[tuple[Path, dict]]:
    out = []
    for f in sorted(DATA.glob("strokes_*.json")):
        try:
            out.append((f, json.loads(f.read_text())))
        except (OSError, ValueError):
            continue               # a half-written file never breaks a task
    return out


_EXTRA = _extra_files()
ARM.update({d["family"]: float(d.get("arm_m", 0.47)) for _, d in _EXTRA if "family" in d})
EXTRA_KINDS = sorted({s["kind"] for _, d in _EXTRA for s in d.get("strokes", []) if s.get("kind")} - set(KINDS))

# the loop's knobs, merged into each task's PARAMS. line = the old straight min-jerk stroke (unchanged default).
# stroke_rec: which kind of recorded stroke; auto = the kind the task's own stroke is (one hand / two / stepping)
# stroke_parts: which parts of the recorded shape are used (timing = only its speed along the straight line; + lift:
# its vertical move too; + side: its sideways bow too), to tell which part helps or hurts
PARAMS = {
    "stroke_shape": ("line", ["line", "g1_rec", "g1_fit", "human", *(d["family"] for _, d in _EXTRA if "family" in d)]),
    "stroke_rec": ("auto", ["auto", *KINDS, *EXTRA_KINDS]),
    "stroke_parts": ("all", ["all", "timing", "timing+lift", "timing+side"]),
}


@dataclass
class Shape:
    name: str
    family: str          # g1_rec | human
    kind: str
    a: np.ndarray        # along-travel, 0 at the grip, 1 at the release (may overshoot in between)
    lat: np.ndarray      # m, sideways (toward the robot's front) at the recording's scale
    up: np.ndarray       # m, vertical
    length: float        # m, recorded horizontal travel grip -> release
    dur: float           # s, recorded hold
    two_hand: bool
    spacing: float       # m, mean distance between the hands during the hold (two-handed strokes)

    def at(self, tau: float) -> tuple[float, float, float]:
        return (float(np.interp(tau, TAU, self.a)), float(np.interp(tau, TAU, self.lat)),
                float(np.interp(tau, TAU, self.up)))


def _frame(end_xy: np.ndarray, fwd: np.ndarray, left: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unit along and lat for a horizontal stroke `end_xy`, given the body's forward and left (the same rule on the
    recording and in the sim, so a shape maps the same way round)."""
    a = end_xy / (np.linalg.norm(end_xy) + 1e-9)
    lat = np.array([-a[1], a[0]])
    ref = fwd if abs(a @ fwd) < 0.7 else left
    return a, lat * (1.0 if lat @ ref >= 0 else -1.0)


def _shape(name, family, kind, t, D, other=None) -> Shape | None:
    """D: grasp-point displacement from the grip (N x 3, recording's heading frame: x forward, y left, z up)."""
    from scipy.interpolate import PchipInterpolator
    t = np.asarray(t, float) - t[0]
    end = D[-1, :2]
    L = float(np.linalg.norm(end))
    if L < 0.1 or t[-1] <= 0:
        return None
    a_hat, lat_hat = _frame(end, np.array([1.0, 0.0]), np.array([0.0, 1.0]))
    tau = t / t[-1]
    f = PchipInterpolator(tau, np.c_[D[:, :2] @ a_hat / L, D[:, :2] @ lat_hat, D[:, 2]], axis=0)(TAU)
    two = other is not None and float(np.linalg.norm(other[-1, :2] - other[0, :2])) > 0.5 * L
    spacing = float(np.linalg.norm(other - (D + 0), axis=1).mean()) if other is not None else 0.0
    return Shape(name, family, kind, f[:, 0], f[:, 1], f[:, 2], L, float(t[-1]), two, spacing)


def _g1() -> list[Shape]:
    d = json.loads((DATA / "unitree_bed_strokes.json").read_text())
    out = []
    for s in d["snippets"]:
        hi = 0 if s["hand"] == "left" else 1
        b, pz, pit = np.array(s["base"]), np.array(s["pelvis_z"]), np.array(s["pitch"])

        def world(h):
            # pelvis frame -> the snippet start's gravity-aligned heading frame: undo the pelvis pitch, then the base
            h = np.asarray(h, float)
            c, sn = np.cos(pit), np.sin(pit)
            x, y, z = h[:, 0] * c + h[:, 2] * sn, h[:, 1], -h[:, 0] * sn + h[:, 2] * c
            cy, sy = np.cos(b[:, 2]), np.sin(b[:, 2])
            return np.c_[cy * x - sy * y + b[:, 0], sy * x + cy * y + b[:, 1], z + pz]

        held = np.where(np.array(s["closed"], bool)[:, hi])[0]
        i0, i1 = held[0], held[-1] + 1
        W, O = world(s["hand_l" if hi == 0 else "hand_r"]), world(s["hand_r" if hi == 0 else "hand_l"])
        sh = _shape(f"g1:{s['dataset']}:{s['episode']}", "g1_rec", s["kind"], s["t"][i0:i1], W[i0:i1] - W[i0],
                    O[i0:i1] - W[i0])
        if sh:
            sh.two_hand = s["kind"] == "bimanual_pull"
            sh.spacing = float(np.linalg.norm(W[i0:i1] - O[i0:i1], axis=1).mean())
            out.append(sh)
    return out


def _human() -> list[Shape]:
    d = json.loads((DATA / "hotel_linen_human.json").read_text())
    out = []
    for s in d["stroke_snippets"]["items"]:
        h = s["hand"]
        o = "r" if h == "l" else "l"
        dur = s["video_t1"] - s["video_t0"]
        sm = [x for x in s["samples"] if -0.05 <= x["t"] <= dur + 0.05 and x.get(h) and x.get(o)]
        if len(sm) < 8:
            continue
        W, O = np.array([x[h] for x in sm]), np.array([x[o] for x in sm])
        if np.linalg.norm(np.diff(W, axis=0), axis=1).max() > 0.3:
            continue             # a cutaway or a lost track, not a hand
        D = W - W[0]
        if np.linalg.norm(D[-1, :2]) < 0.6 * np.linalg.norm(D[-1]):
            continue             # mostly up or down: not a pull
        e = D[-1, :2] / np.linalg.norm(D[-1, :2])
        kind = "pull_to_robot" if e[0] < -0.7 else "stand_pull"
        sh = _shape(f"human:{s['video']}:{s['phase']}", "human", kind, [x["t"] for x in sm], D, O - W[0])
        if sh:
            if sh.two_hand:
                sh.kind = "bimanual_pull"
            sh.spacing = float(np.linalg.norm(W - O, axis=1).mean())
            out.append(sh)
    return out


def _files() -> list[Shape]:
    """New recorded strokes in data/strokes_*.json (format in the module doc)."""
    out = []
    for f, d in _EXTRA:
        fam = d.get("family")
        for i, s in enumerate(d.get("strokes", [])):
            try:
                W = np.asarray(s["hand"], float)
                O = np.asarray(s["other"], float) if s.get("other") else None
                D = W - W[0]
                kind = s.get("kind")
                if not kind:
                    e = D[-1, :2] / (np.linalg.norm(D[-1, :2]) + 1e-9)
                    kind = "pull_to_robot" if e[0] < -0.7 else "stand_pull"
                sh = _shape(f"{fam}:{s.get('name', i)}", fam, kind, s["t"], D, None if O is None else O - W[0])
            except (KeyError, ValueError, IndexError):
                continue
            if sh:
                if sh.two_hand and not s.get("kind"):
                    sh.kind = "bimanual_pull"
                out.append(sh)
    return out


@lru_cache(maxsize=1)
def library() -> tuple[Shape, ...]:
    return tuple(_g1() + _human() + _files())


@lru_cache(maxsize=16)
def shape(family: str, kind: str) -> Shape:
    """The mean shape of a family's strokes of this kind (all of the family's when it has none of that kind)."""
    if family == "g1_fit":
        fit = json.loads((DATA / "unitree_stroke_fit.json").read_text())["kinds"]
        k = fit.get(kind) or fit["stand_pull"]
        p = {n: v[1] for n, v in k["p10_p50_p90"].items()}
        return Shape(f"g1_fit:{kind}:mean{k['n']}", family, kind, np.array(k["mean"]["a"]), np.array(k["mean"]["lat"]),
                     np.array(k["mean"]["up"]), p["length"], p["dur"], kind == "bimanual_pull", p["spacing"])
    fam = [s for s in library() if s.family == family]
    if not fam:
        raise ValueError(f"no recorded strokes for {family!r}")
    sel = [s for s in fam if s.kind == kind] or fam
    mean = lambda f: np.mean([getattr(s, f) for s in sel], axis=0)
    return Shape(f"{family}:{kind}:mean{len(sel)}", family, kind, mean("a"), mean("lat"), mean("up"),
                 float(mean("length")), float(mean("dur")), any(s.two_hand for s in sel), float(mean("spacing")))


def ranges(kind: str, family: str = "g1_fit") -> dict:
    """Stroke parameters of the real strokes of one kind: g1_fit = p10 / p50 / p90 over all of that kind in Unitree's
    datasets (fit_strokes.py); g1_rec / human = (min, median, max) over the snippets."""
    if family == "g1_fit":
        k = json.loads((DATA / "unitree_stroke_fit.json").read_text())["kinds"].get(kind)
        return {"n": k["n"], **{n: tuple(v) for n, v in k["p10_p50_p90"].items()}} if k else {"n": 0}
    sel = [s for s in library() if s.family == family and s.kind == kind]
    q = lambda v: tuple(round(float(x), 3) for x in (np.min(v), np.median(v), np.max(v)))
    return {"n": len(sel),
            "length_m": q([s.length for s in sel]),
            "lift_m": q([s.up.max() for s in sel]),
            "end_height_m": q([s.up[-1] for s in sel]),
            "hold_s": q([s.dur for s in sel]),
            "speed_m_s": q([s.length / s.dur for s in sel]),
            "spacing_m": q([s.spacing for s in sel])} if sel else {"n": 0}


def chosen(sim, kind: str) -> Shape | None:
    """The shape the run's params ask for (None for the straight line)."""
    fam = sim.params.get("stroke_shape", PARAMS["stroke_shape"][0])
    if fam == "line":
        return None
    rec = sim.params.get("stroke_rec", PARAMS["stroke_rec"][0])
    sh = shape(fam, kind if rec == "auto" else rec)
    parts = sim.params.get("stroke_parts", PARAMS["stroke_parts"][0])
    if parts != "all":
        zero = np.zeros_like(sh.a)
        sh = Shape(f"{sh.name}:{parts}", sh.family, sh.kind, sh.a, sh.lat if "side" in parts else zero,
                   sh.up if "lift" in parts else zero, sh.length, sh.dur, sh.two_hand, sh.spacing)
    return sh


def pull(sim, hands, delta, sec: float, step: bool = False, waist: bool | None = True, kind: str | None = None) -> bool:
    """A task's held stroke along a recorded shape, when its params ask for one; returns False (and does nothing) for
    the straight line, so the task then does what it always did."""
    kind = kind or ("bimanual_pull" if len(hands) > 1 else "step_pull" if step else "stand_pull")
    sh = chosen(sim, kind)
    if sh is None or float(np.linalg.norm(np.asarray(delta, float)[:2])) < 0.02:
        return False
    follow(sim, list(hands), delta, sec, sh, step=step, waist=waist)
    return True


def follow(sim, hands, delta, sec: float, sh: Shape, step: bool = False, waist: bool | None = None):
    """Move the hands (all by the same offset, keeping their spacing) along shape `sh` laid over the straight stroke
    `delta`: the along-travel follows the recording's timing to |delta_xy|, the sideways and vertical excursions are
    the recording's (scaled to this robot's reach) on top of the straight line, which still ends at delta (its z is the
    task's own lift). step: side-step along like Sim.carry_stroke (the hands' world path does not depend on the feet).
    Closed loop like Sim.reach: each policy step the IK is solved again toward the next point on the path."""
    import sim as S
    delta = np.asarray(delta, dtype=float)
    r, d = sim.r, sim.d
    L = float(np.linalg.norm(delta[:2]))
    yaw = r.yaw(d)
    fwd, left = np.array([np.cos(yaw), np.sin(yaw)]), np.array([-np.sin(yaw), np.cos(yaw)])
    if L < 1e-3:
        a_hat, lat_hat = fwd, left
    else:
        a_hat, lat_hat = _frame(delta[:2], fwd, left)
    k = S.REACH[sim.robot] / ARM[sh.family]
    lat = np.clip(sh.lat * k, -MAX_EXCURSION, MAX_EXCURSION)
    up = np.clip(sh.up * k, -MAX_EXCURSION, MAX_EXCURSION)
    path = (sh.a[:, None] * np.r_[L * a_hat, 0.0][None, :] + lat[:, None] * np.r_[lat_hat, 0.0][None, :]
            + (np.clip(sh.a, 0, 1)[:, None] * delta[2] + up[:, None]) * np.array([0.0, 0.0, 1.0]))
    # never faster than Sim.reach's min-jerk at REACH_SPEED: its peak is 1.875 x the mean
    vmax = float(np.max(np.linalg.norm(np.diff(path, axis=0), axis=1)) * (len(TAU) - 1))
    lay = sim.layout
    cx, cy = lay.bed_center
    bw, bl = lay.bed_size
    walk = None
    if step:
        if waist is None:
            waist = sim.robot != "g1"
        speed = float(np.clip(1.15 * L / max(sec, 0.1), 0.2, 0.45))
        u = delta[:2] / (L + 1e-9)
        walk = [float(speed * u @ fwd), float(speed * u @ left), 0.0]
        fmin, smin = S.MIN_CMD.get(sim.robot, (0.15, 0.25))
        if 0.02 < abs(walk[0]) < fmin:
            walk[0] = fmin * np.sign(walk[0])
        if 0.02 < abs(walk[1]) < smin:
            walk[1] = smin * np.sign(walk[1])
        t0 = sim.t
        while np.degrees(sim.tilt()) > S.CARRY_TILT_DEG and sim.t - t0 < 2.0:
            sim.reach({h: sim.grasp_point(h) for h in hands}, 0.2, waist=False, settle=0.0)
    else:
        sec = max(sec, vmax / (S.REACH_SPEED * 1.875))
    waist = bool(waist)
    start = {h: sim.grasp_point(h) for h in hands}
    n = max(1, int(round(sec / r.step_dt)))
    m = int(round(0.3 / r.step_dt))
    for i in range(1, n + m + 1):
        s = min(1.0, i / n)
        off = np.array([np.interp(s, TAU, path[:, j]) for j in range(3)])
        via = {}
        for h in hands:
            p = start[h] + off
            if abs(p[0] - cx) < bw / 2 + 0.02 and abs(p[1] - cy) < bl / 2 + 0.02:
                p[2] = max(p[2], min(start[h][2], lay.mattress_top + 0.02))   # never pressed into the mattress
            if walk is None:
                p = _within_reach(sim, h, p, waist)
            via[h] = p
        seed = dict(r.arm_override)
        if not waist:
            own = getattr(r, "policy_target", r.target)
            for j in r.waist:
                if j in seed:
                    seed[j] += s * (float(own[j]) - seed[j])
                    if s >= 1.0:
                        del seed[j]
        r.arm_override = {**seed, **sim.ik.solve(d, via, q_arm=seed, waist=waist, iters=12)}
        if walk is not None:
            r.cmd = np.asarray(walk if s < 1.0 else [0.0, 0.0, 0.0], dtype=float)
        sim.tick()
        if np.degrees(sim.tilt()) > S.TILT_REFLEX_DEG and not sim._in_reflex:
            sim.event("balance reflex", tilt_deg=round(float(np.degrees(sim.tilt())), 1))
            r.cmd = np.zeros(3)
            sim._in_reflex = True
            try:
                for side in list(sim.pinch.held):
                    if sim.pinch.held[side]:
                        sim.release(side)
                sim.arms_home(0.8)
            finally:
                sim._in_reflex = False
            break
    r.cmd = np.zeros(3)
    end = {h: start[h] + path[-1] for h in hands}
    sim.event("stroke", shape=sh.name, step=bool(step), sec=round(sec, 2),
              err_m={h: round(float(np.linalg.norm(sim.grasp_point(h) - end[h])), 3) for h in hands})


def _within_reach(sim, side: str, p: np.ndarray, waist: bool) -> np.ndarray:
    """Sim._reachable without its event per call (this runs every policy step)."""
    import sim as S
    b = sim._shoulder.get(side)
    if b is None:
        return p
    s = sim.d.xpos[b]
    v = p - s
    dist = float(np.linalg.norm(v))
    lim = S.REACH[sim.robot] + 0.08 + (0.06 if waist else 0.0)
    lim = max(lim, float(np.linalg.norm(sim.grasp_point(side) - s)))
    return s + v * (lim / dist) if dist > lim else p


if __name__ == "__main__":
    for s in library():
        print(f"{s.name:40s} {s.kind:14s} L {s.length:.2f} m  {s.dur:.1f} s  lat {s.lat.min():+.2f}..{s.lat.max():+.2f}"
              f"  up {s.up.min():+.2f}..{s.up.max():+.2f}  a max {s.a.max():.2f}  two {s.two_hand}")
    for k in KINDS:
        print(k, ranges(k))
