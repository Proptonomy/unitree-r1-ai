"""A scripted player for the teleop game: connects like a browser page, claims both hands, and plays a task with the
same honest grips a person has (the server decides what each grip catches), so its runs show live in the game's page
and can be saved as demonstrations (tagged "bot").

    sim/household/.venv/bin/python sim/teleop/bot.py --url ws://127.0.0.1:8799/ws --task cover_off [--episodes 3] [--save]

Run it against its own game server (the demo server on the 4070 PC, :8799 over an ssh tunnel), never the one a
person is playing on: it claims both hands. Watch it through a page pointed at that server (Vite on :5198).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import numpy as np
from websockets.asyncio.client import connect

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "household"))
import bags  # noqa: E402
import dex5  # noqa: E402
import linen as L  # noqa: E402

HANDS = ("left", "right")
HZ = 30
BED_TOP = 0.55


def palm_down_quat(side: str, yaw: float = np.pi / 2, roll: float = 0.0) -> list:
    """As scene.palm_down_quat: palm down, fingers toward `yaw`; (w, x, y, z)."""
    r = np.pi / 2 + roll if side == "left" else -np.pi / 2 - roll
    qy = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
    qr = np.array([np.cos(r / 2), np.sin(r / 2), 0, 0])
    w1, x1, y1, z1 = qy
    w2, x2, y2, z2 = qr
    return [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]


def hand_quat(side: str, yaw: float = np.pi / 2, roll: float = 0.0, pitch: float = 0.0) -> list:
    """palm_down_quat, then pitched fingers-down by `pitch` about the horizontal axis across the fingers (teleop's
    check: a pillow grip inside the opening at 0-75 degrees; keep it within 0-60, a real wrist's range)."""
    q = palm_down_quat(side, yaw, roll)
    if not pitch:
        return q
    ax = np.array([np.sin(yaw), -np.cos(yaw), 0.0])         # horizontal, across fingers pointing at yaw
    h = -pitch / 2
    return qmul([np.cos(h), *(np.sin(h) * ax)], q)


def rotate(q, v):
    w, x, y, z = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    return R @ np.asarray(v)


# the cloth the game runs (scene.SPEC, linen.NORDIC since v24) and its cover's grid (bags.bag_points: the same order
# as its flex vertices): top/bottom layers, the opening (both layers), its top edge, and the closed end
SPEC = getattr(L, "NORDIC", L.S)
_, _, TOP, BOT = bags.bag_points((1.0, 1.0), SPEC.cover_count, 0.01)
OPEN_TOP = [int(TOP[i, 0]) for i in range(SPEC.cover_count[0])]
HEM = bags.opening(SPEC.cover_count)
CLOSED = bags.closed_end(SPEC.cover_count)
# palm-down hand geometry (as scene.py): the grasp point and the palm's centre relative to the wrist
sys.path.insert(0, str(HERE))
import scene as SC  # noqa: E402
_Q0 = {s: palm_down_quat(s) for s in HANDS}
G_OFF = {s: rotate(_Q0[s], dex5.GRASP[s]) for s in HANDS}
P_OFF = {s: rotate(_Q0[s], [SC.PALM_POS[0], (-1 if s == "left" else 1) * SC.PALM_POS[1], 0]) for s in HANDS}


class Bot:
    def __init__(self, url: str, name: str = "bot"):
        self.url, self.name = url, name
        self.frame = None
        self.status = None
        self.client = None
        self.seq = 0
        self.events: list = []
        self.tgt = {s: {"grasp": None, "yaw": np.pi / 2, "roll": 0.0, "pitch": 0.0, "grip": 0, "mode": "auto"} for s in HANDS}
        self.robot_dy = 0.0           # the robot's side-step along the bed (pillow scenes)
        self.robot_dx = 0.0           # and its step toward the bed

    # ---- connection ----------------------------------------------------------------------------------------------
    async def __aenter__(self):
        self.ws = await connect(self.url, max_size=8_000_000)
        self.reader = asyncio.create_task(self._read())
        while self.frame is None or self.client is None:
            await asyncio.sleep(0.05)
        await self.send({"type": "hello", "name": self.name})
        await self.send({"type": "claim", "hands": list(HANDS)})
        return self

    async def __aexit__(self, *a):
        await self.send({"type": "claim", "hands": []})
        self.reader.cancel()
        await self.ws.close()

    async def _read(self):
        async for raw in self.ws:
            m = json.loads(raw)
            if m["type"] == "welcome":
                self.client = m["client"]
            elif m["type"] == "scene":
                self.bodies = [b if isinstance(b, str) else b.get("name") for b in m.get("bodies", [])]
            elif m["type"] == "frame":
                self.frame = m
            elif m["type"] == "status":
                self.status = m

    async def send(self, m: dict):
        await self.ws.send(json.dumps(m))

    # ---- state ---------------------------------------------------------------------------------------------------
    def cloth(self, name: str) -> np.ndarray:
        return np.asarray(self.frame["f"][name]).reshape(-1, 3)

    def grasp_of_wrist(self, side: str) -> np.ndarray:
        w = self.frame["wrists"][side]
        return np.asarray(w["pos"]) + rotate(w["quat"], dex5.GRASP[side])

    def body_pos(self, name: str) -> np.ndarray | None:
        names = getattr(self, "bodies", [])
        if name not in names:
            return None
        k = 7 * names.index(name)
        return np.asarray(self.frame["b"][k:k + 3])

    def body_quat(self, name: str) -> np.ndarray | None:
        names = getattr(self, "bodies", [])
        if name not in names:
            return None
        k = 7 * names.index(name)
        return np.asarray(self.frame["b"][k + 3:k + 7])

    def hand(self, side: str) -> dict:
        return (self.frame.get("hands") or {}).get(side, {})

    def score(self) -> dict:
        return self.frame["score"]

    # ---- acting --------------------------------------------------------------------------------------------------
    def sync(self):
        """Targets from where the hands are (at the start, and after a reset)."""
        for s in HANDS:
            self.tgt[s]["grasp"] = self.grasp_of_wrist(s)

    async def tick(self):
        hands = {}
        for s in HANDS:
            t = self.tgt[s]
            q = hand_quat(s, t["yaw"], t["roll"], t.get("pitch", 0.0))
            wrist = np.asarray(t["grasp"]) - rotate(q, dex5.GRASP[s])
            hands[s] = {"pos": [float(v) for v in wrist], "quat": [float(v) for v in q], "grip": t["grip"], "mode": t["mode"]}
        self.seq += 1
        await self.send({"type": "action", "seq": self.seq, "src": "script", "hands": hands,
                         "robot": {"dy": self.robot_dy, "dx": self.robot_dx}})
        # paced by the simulation, not the wall clock: wait for the frame that applied this action (when the server
        # runs slower than real time, wall-clock pacing made every motion 2-3x faster in sim time, measured on the PC)
        t0 = time.time()
        while time.time() - t0 < 2.0:
            await asyncio.sleep(0.005)
            f = self.frame or {}
            acks = f.get("acks") or {}
            if (acks.get(str(self.client)) or acks.get(self.client) or f.get("ack") or 0) >= self.seq:
                break

    async def wait(self, sec: float):
        for _ in range(max(1, int(sec * HZ))):
            await self.tick()

    async def move(self, goals: dict, speed: float = 0.35, lift: float | None = None):
        """Grasp points to `goals` (side -> point) along min-jerk straight lines at about `speed` m/s; with `lift`,
        up to that height first, across, then down (over the cloth instead of through it)."""
        if lift is not None:
            ups = {s: np.array([*self.tgt[s]["grasp"][:2], max(lift, self.tgt[s]["grasp"][2])]) for s in goals}
            await self.move(ups, speed)
            overs = {s: np.array([g[0], g[1], ups[s][2]]) for s, g in goals.items()}
            await self.move(overs, speed)
        start = {s: np.asarray(self.tgt[s]["grasp"], float) for s in goals}
        dist = max(float(np.linalg.norm(np.asarray(g) - start[s])) for s, g in goals.items())
        n = max(2, int(dist / speed * HZ))
        for k in range(1, n + 1):
            u = k / n
            u = 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5
            for s, g in goals.items():
                self.tgt[s]["grasp"] = start[s] + u * (np.asarray(g) - start[s])
            await self.tick()

    async def move_for(self, goals: dict, sec: float):
        """Grasp points to `goals` along min-jerk straight lines in `sec` of simulated time."""
        start = {s: np.asarray(self.tgt[s]["grasp"], float) for s in goals}
        n = max(1, int(sec * HZ))
        for k in range(1, n + 1):
            u = k / n
            u = 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5
            for s, g in goals.items():
                self.tgt[s]["grasp"] = start[s] + u * (np.asarray(g) - start[s])
            await self.tick()

    async def grip(self, side: str, on: bool = True, mode: str = "auto") -> dict:
        self.tgt[side]["grip"], self.tgt[side]["mode"] = (1 if on else 0), mode
        await self.wait(0.3)
        return self.hand(side)

    async def reset(self, task: str, seed: int | None = None):
        old = (self.status or {}).get("id")
        await self.send({"type": "reset", "task": task, **({"seed": seed} if seed is not None else {})})
        t0 = time.time()
        while time.time() - t0 < 30:          # wait for the new episode (the old status also says "not running")
            await asyncio.sleep(0.2)
            s = self.status or {}
            if s.get("id") != old and s.get("task") == task and not s.get("running"):
                break
        await asyncio.sleep(0.5)
        self.robot_dy = self.robot_dx = 0.0
        self.sync()
        for s in HANDS:
            self.tgt[s].update(grip=0, mode="auto", yaw=np.pi / 2, roll=0.0, pitch=0.0)

    def say(self, *a):
        sc = self.score() if self.frame else {}
        self.events.append({"t": round(self.frame["t"], 2) if self.frame else 0, "inside": sc.get("inside"),
                            "on_bed": sc.get("on_bed"), "msg": " ".join(str(x) for x in a)})
        print(f"[{self.frame['t'] if self.frame else 0:6.1f}s inside {sc.get('inside', 0):.2f} on_bed {sc.get('on_bed', 0):.2f}]", *a,
              flush=True)


# ---- strategies -------------------------------------------------------------------------------------------------
P = {"mouth": 0.22, "hold_in": 0.08, "take_in": 0.15, "pull": 0.45}     # bot.py --set key=value overrides


async def cover_off(b: Bot) -> bool:
    """As a person does: lift the top layer at the opening so the duvet's end shows, hold that bare end with the
    left hand, then take the cover near its closed end with the right and draw it off toward the head, re-gripping."""
    C = b.cloth("cover1")
    op, cl = C[OPEN_TOP].mean(axis=0), C[CLOSED].mean(axis=0)
    axis = (cl - op)[:2] / np.linalg.norm((cl - op)[:2])          # opening -> closed end, in the bed plane
    b.say(f"opening at {np.round(op, 2)}, closed end at {np.round(cl, 2)}")
    # 1. the right hand takes the opening's top layer and lifts it into a mouth
    await b.move({"right": op + np.array([0, 0, 0.03])}, lift=op[2] + 0.15)
    h = await b.grip("right")
    b.say("right on the opening:", h.get("holding"), h.get("cover_points"), h.get("duvet_points"))
    await b.move({"right": b.tgt["right"]["grasp"] + np.array([0, 0, P["mouth"]]) - 0.05 * np.r_[axis, 0]})
    # 2. the left hand to the duvet's end, just inside the mouth, and grips the duvet ("duvet first")
    D = b.cloth("duvet1")
    end = D[np.argmin((D[:, :2] - op[:2]) @ axis)]                # the duvet point nearest the opening
    await b.move({"left": end + np.array([0, 0, 0.12]) + P["hold_in"] * np.r_[axis, 0]}, lift=end[2] + 0.2)
    await b.move({"left": end + P["hold_in"] * np.r_[axis, 0] + np.array([0, 0, 0.01])})
    h = await b.grip("left", mode="duvet")
    b.say("left on the duvet:", h.get("holding"), h.get("cover_points"), h.get("duvet_points"))
    # a grip that caught the cover too (stack) pins them together: let go and try a little further out / in
    # (in the first batch the bare-duvet grip worked in 2 of 4 tries and the episode was lost without it)
    for k, shift in enumerate((-0.03, 0.03, -0.06, 0.06)):
        if h.get("holding") == "duvet":
            break
        await b.grip("left", False)
        spot = end + (P["hold_in"] + shift) * np.r_[axis, 0]
        await b.move({"left": spot + np.array([0, 0, 0.08])})
        await b.move({"left": spot + np.array([0, 0, 0.01])})
        h = await b.grip("left", mode="duvet")
        b.say(f"left retry {k + 1} at {shift:+.2f} m:", h.get("holding"), h.get("cover_points"), h.get("duvet_points"))
    if h.get("holding") != "duvet":
        b.say("could not get the duvet alone; holding", h.get("holding"))
    # 3. the right lets go of the opening and draws the cover off toward the head, a stroke at a time
    await b.grip("right", False)
    for stroke in range(8):
        C = b.cloth("cover1")
        cl = C[CLOSED].mean(axis=0)
        take = cl - P["take_in"] * np.r_[axis, 0]
        await b.move({"right": take + np.array([0, 0, 0.02])}, lift=max(take[2], C[:, 2].max()) + 0.12)
        h = await b.grip("right")
        await b.move({"right": b.tgt["right"]["grasp"] + P["pull"] * np.r_[axis, 0] + np.array([0, 0, 0.1])}, speed=0.3)
        b.say(f"stroke {stroke + 1}: right held {h.get('holding')} {h.get('cover_points')}+{h.get('duvet_points')},",
              f"grip force {b.hand('right').get('grip_force')}")
        await b.grip("right", False)
        if b.score().get("success"):
            break
    await b.grip("left", False)
    await b.wait(1.0)
    b.say("done:", "SUCCESS" if b.score().get("success") else "not yet")
    return bool(b.score().get("success"))


# ---- pillows: the case is a bag like the cover (bags.bag_points with linen.S.case_count) -------------------------
_, _, CTOP, CBOT = bags.bag_points((1.0, 1.0), SC.CASE_SPEC.case_count, 0.01)
CASE_OPEN_TOP = [int(CTOP[i, 0]) for i in range(SC.CASE_SPEC.case_count[0])]
CASE_OPEN_BOT = [int(CBOT[i, 0]) for i in range(SC.CASE_SPEC.case_count[0])]
CASE_CLOSED = bags.closed_end(SC.CASE_SPEC.case_count)
PILLOW_HALF = np.asarray(SC.CASE_SPEC.pillow_half)
Q = {"mouth": 0.12, "push": 0.2, "regrip": 0.12, "strokes": 8, "reach": 0.25, "pull_out": 0.45, "pitch": 45, "apart_s": 3.0,
     "seam_out": 0.08}


def _case(b: Bot):
    name = next((c for c in ("case1", "case") if c in b.frame["f"]), None)
    C = b.cloth(name)
    op, cl = C[CASE_OPEN_TOP].mean(axis=0), C[CASE_CLOSED].mean(axis=0)
    ax = (cl - op)[:2] / np.linalg.norm((cl - op)[:2])
    return C, op, cl, np.r_[ax, 0.0]


async def case_on(b: Bot) -> bool:
    """Stuffing, as a person does: the left hand holds the case open (its opening's top layer, lifted into a mouth);
    the right takes the bare pillow by its far end and pushes it into the mouth a stroke at a time, letting go and
    taking a new hold further back each time, until the case is on."""
    C, op, cl, ax = _case(b)
    p = b.body_pos("pillow1")
    b.say(f"case opening {np.round(op, 2)}, pillow {np.round(p, 2) if p is not None else '?'}")
    await b.move({"left": op + np.array([0, 0, 0.02])}, lift=op[2] + 0.12)
    # the top layer only (as a person pinches it): with both layers the lift raised the bottom one too and the pillow
    # went under the case (the user saw it); "top" is the server's top-layer grip mode
    h = await b.grip("left", mode="top")
    b.say("left on the opening:", h.get("holding"), h.get("cover_points"))
    await b.move({"left": b.tgt["left"]["grasp"] + np.array([0, 0, Q["mouth"]])})
    for k in range(int(Q["strokes"])):
        p = b.body_pos("pillow1")
        if p is None:
            b.say("no pillow body in the scene"); return False
        # the pillow's end away from the case: its centre minus half its length along the case's axis
        back = p - ax * (PILLOW_HALF[1] - Q["regrip"]) + np.array([0, 0, PILLOW_HALF[2]])
        await b.move({"right": back + np.array([0, 0, 0.02])}, lift=back[2] + 0.15)
        h = await b.grip("right", mode="duvet")          # the pillow first (Shift): its bare end, not the case
        await b.move({"right": b.tgt["right"]["grasp"] + Q["push"] * ax}, speed=0.25)
        b.say(f"push {k + 1}: right held {h.get('holding')}, inside {b.score().get('inside'):.2f}")
        await b.grip("right", False)
        await b.move({"right": b.tgt["right"]["grasp"] + np.array([0, 0, 0.1])})
        if b.score().get("success"):
            break
    await b.grip("left", False)
    await b.wait(1.0)
    b.say("done:", "SUCCESS" if b.score().get("success") else "not yet")
    return bool(b.score().get("success"))


TIP = {"left": np.array([0.225, -0.026, 0.0]), "right": np.array([0.225, 0.026, 0.0])}   # straight fingertips, wrist frame


async def case_off(b: Bot) -> bool:
    """The recipe that won with honest grips (teleop case_bench.py, case friction 0.5): the left hand takes the case's
    closed-end seam 3 cm past it from above (a case grip); the right, pitched 45 degrees fingers-down, brings its
    straight fingertips to just inside the opening at the pillow's end and takes the pillow (pillow first); then the
    hands move apart together, 0.45 m each over 3 s, and let go: one stroke."""
    C, op, cl, ax = _case(b)
    z = np.array([0, 0, 1.0])
    take = cl + Q["seam_out"] * ax + 0.01 * z       # past the seam: nearer points than the seam's would be over the pillow
    await b.move({"left": take + 0.12 * z}, lift=C[:, 2].max() + 0.15)
    await b.move_for({"left": take}, 0.5)
    h = await b.grip("left")
    b.say("left on the closed end:", h.get("holding"), h.get("cover_points"))
    p = b.body_pos("pillow1")
    b.tgt["right"]["pitch"] = np.radians(Q["pitch"])
    b.tgt["right"]["yaw"] = float(np.arctan2(ax[1], ax[0]))        # fingers along the case, into the opening
    q = hand_quat("right", b.tgt["right"]["yaw"], 0.0, b.tgt["right"]["pitch"])
    tip2grasp = rotate(q, dex5.GRASP["right"]) - rotate(q, TIP["right"])
    face = (p - ax * PILLOW_HALF[1]) if p is not None else op + 0.02 * ax   # the pillow's end at the opening
    await b.move({"right": face - 0.15 * ax + 0.08 * z + tip2grasp}, lift=face[2] + 0.2)
    await b.move_for({"right": face - 0.01 * ax + tip2grasp}, 0.8)
    h = await b.grip("right", mode="duvet")          # the pillow first
    b.say("right inside:", h.get("holding"), h.get("cover_points"), h.get("duvet_points"))
    await b.move_for({"right": b.tgt["right"]["grasp"] - Q["pull_out"] * ax + 0.02 * z,
                      "left": b.tgt["left"]["grasp"] + Q["pull_out"] * ax + 0.01 * z}, Q["apart_s"])
    b.say("pulled apart:", f"left {b.hand('left').get('grip_force')} N, right {b.hand('right').get('grip_force')} N")
    await b.grip("right", False)
    await b.grip("left", False)
    await b.wait(1.0)
    b.say("done:", "SUCCESS" if b.score().get("success") else "not yet")
    return bool(b.score().get("success"))


C_ON = {"strokes": 12, "hold_from_head": 0.25, "pull": 0.3}


async def cover_on(b: Bot) -> bool:
    """The method that won with honest grips (cloth_bench.honest, --hold head, on linen.NORDIC): the left hand presses
    onto cover + duvet together 0.25 m from the duvet's head end and closes (a stack grip: it keeps the cover's closed
    end on the duvet's head); the right takes the opening's edge from the foot side and pulls 0.3 m toward the foot,
    a stroke at a time, the opening's two sides taking turns."""
    D = b.cloth("duvet1")
    x0 = float(D[:, 0].mean())
    xl = x0 - 0.3 * SPEC.duvet_size[0] / 0.74 * 0.5
    hy = float(D[:, 1].max()) - C_ON["hold_from_head"]
    C = b.cloth("cover1")
    near = np.linalg.norm(np.r_[C[:, :2], D[:, :2]] - [xl, hy], axis=1) < 0.15
    top = float(np.r_[C[:, 2], D[:, 2]][near].max()) if near.any() else 0.75
    # the wrist so that the palm's bottom is 1 cm into the stack's top, then the grasp point that goes with it
    w = np.array([xl - P_OFF["left"][0], hy - P_OFF["left"][1], top - 0.01 - P_OFF["left"][2]])
    await b.move_for({"left": w + G_OFF["left"] + np.array([0, 0, 0.15])}, 0.5)
    await b.move_for({"left": w + G_OFF["left"]}, 0.5)
    h = await b.grip("left")
    b.say("left on the head end:", h.get("holding"), h.get("cover_points"), h.get("duvet_points"))
    for k in range(int(C_ON["strokes"])):
        C, D = b.cloth("cover1"), b.cloth("duvet1")
        E = C[HEM]
        xr = x0 + (x0 - xl) * (1 if k % 2 == 0 else -0.6)            # the opening's two sides take turns
        g = E[np.argmin(np.abs(E[:, 0] - xr) - 0.3 * E[:, 2])]
        # as cloth_bench.honest: straight in from the foot side in three short moves (0.5 / 0.4 / 0.3 s), a 1.2 s pull
        await b.move_for({"right": g + [0, -0.2, 0.06]}, 0.5)
        await b.move_for({"right": g + [0, -0.08, 0.01]}, 0.4)
        await b.move_for({"right": g + [0, 0.02, 0.0]}, 0.3)
        h = await b.grip("right")
        await b.move_for({"right": b.tgt["right"]["grasp"] + [0, -C_ON["pull"], 0.04]}, 1.2)
        f = b.hand("right")
        b.say(f"stroke {k + 1}: right held {h.get('holding')} {h.get('cover_points')}+{h.get('duvet_points')},"
              f" grip {f.get('grip_force')} N")
        await b.grip("right", False)
        await b.move_for({"right": b.tgt["right"]["grasp"] + [0, 0, 0.15]}, 0.3)
        if b.score().get("success"):
            break
    await b.grip("left", False)
    await b.wait(1.0)
    b.say("done:", "SUCCESS" if b.score().get("success") else "not yet")
    return bool(b.score().get("success"))


S_ON = {"mouth": 0.25, "push": 0.3, "draw": 0.15, "tilt": 3.0, "strokes": 10, "in_from_end": 0.06, "off_centre": 0.08,
        "lay": 0.14}


async def case_on_started(b: Bot) -> bool:
    """Finish putting the case on (its end already holds the pillow's end): stuffing with a re-grip, the scripted honest
    method that wins this task (teleop case_bench.py --task case_on_started --stuff --regrip; success in 2 strokes).
    The left pinches the opening's top layer (mode top) and lifts it into a mouth; the right takes the bare pillow 6 cm
    in from its far end, tilted 3 degrees so the entering end rises, and pushes it 0.3 m in while the left draws the
    case 0.15 m back over it; both let go, the left re-takes the opening where it now is, and again."""
    z = np.array([0, 0, 1.0])
    for k in range(int(S_ON["strokes"])):
        C, op, cl, ax = _case(b)
        p = b.body_pos("pillow1")
        side = np.array([ax[1], -ax[0], 0.0])                  # across the pillow
        mid = C[CASE_OPEN_TOP].mean(axis=0)
        above = 0.12 if k == 0 else 0.10
        await b.move({"left": mid + (above + 0.025) * z}, lift=C[:, 2].max() + 0.15)
        await b.move_for({"left": mid + 0.025 * z}, 0.4)
        h = await b.grip("left", mode="top")
        await b.move_for({"left": np.array([*b.tgt["left"]["grasp"][:2], BED_TOP + S_ON["mouth"]])}, 0.6)
        far = p - ax * (PILLOW_HALF[1] - S_ON["in_from_end"]) + side * S_ON["off_centre"] + z * (PILLOW_HALF[2] - 0.01)
        b.tgt["right"]["pitch"] = -np.radians(S_ON["tilt"])     # fingers up a little: the entering end rises
        await b.move({"right": far + 0.12 * z}, lift=far[2] + 0.15)
        await b.move_for({"right": far}, 0.4)
        hr = await b.grip("right", mode="duvet")
        await b.move_for({"right": b.tgt["right"]["grasp"] + S_ON["push"] * ax,
                          "left": b.tgt["left"]["grasp"] - S_ON["draw"] * ax}, 1.5)
        b.say(f"stroke {k + 1}: left {h.get('holding')} {h.get('cover_points')}, right {hr.get('holding')},"
              f" left {b.hand('left').get('grip_force')} N")
        await b.grip("right", False)
        b.tgt["right"]["pitch"] = 0.0
        await b.move_for({"right": b.tgt["right"]["grasp"] + 0.15 * z}, 0.3)
        # lay the opening down before letting go: released 0.25 m up, the case sprang back off the pillow (the first
        # batch reached 0.9-1.0 mid-stroke and dropped to 0.67-0.92 after each release; 1/4 succeeded)
        await b.move_for({"left": np.array([*b.tgt["left"]["grasp"][:2], BED_TOP + S_ON["lay"]])}, 0.6)
        await b.grip("left", False)
        await b.wait(0.5)
        if b.score().get("success") or b.score().get("inside", 0) >= 0.9:
            break
    await b.wait(1.0)
    b.say("done:", "SUCCESS" if b.score().get("success") else "not yet")
    return bool(b.score().get("success"))


# ---- the robot's way (scene VERSION 9+: hands within a standing G1's reach) ------------------------------------
# From the person's videos (docs/human-demos.md): strokes of 8-24 cm with a fresh grip between them, not one long
# pull; the grip detector (the hand's holding kind and its grip force against the limit) decides whether a grip is the
# one wanted and when a stroke stops.
# The put-on that works (localbot, 2026-11-04 03:00: 9 strokes, inside 0.92, area 0.92): the pillow carried level 5 cm
# clear of the bed from near its far end, a 10 cm mouth from the start, no draw (drawing the opening back folded the
# top layer over the pillow). hang (the person's upright step) is kept for a later version, off by default.
# carry_tilt 8 (was 4): in random rooms (put-on alone, 12 rooms, PC 2026-11-04) 4 deg 5/12, 8 deg 9/12, 6 cm strokes
# 1/12, a 14 cm mouth 2/12; the more tilted pillow's leading end goes under the top layer instead of over it.
R = {"stroke": 0.10, "guard": 0.8, "lift_to": 0.78, "shake": 0.03, "lay": 0.14, "strokes": 16, "draw": 0.0,
     "push_in": 0.06, "mouth": 0.10, "mouth0": 0.10, "lead": 0.12, "lift_end": 0.03, "carry": 1.0, "carry_h": 0.08,
     "hang_at": 0.0, "hang_to": 0.72, "pin_in": 0.13, "step_side": -0.09, "follow": 0.0,
     "carry_tilt": 8.0, "adapt": 1.0, "gap": 0.14, "clear": 0.015, "mouth_max": 0.20,
     "unslide": 1.0, "tilt_max": 10.0, "step_on_reach": 0.10, "keep_in": 0.04,
     "steer": 0.0, "mouth_yaw": 0.0, "press": 0.0, "press_lead": 0.04}   # steer (the leading end's height corrected every 2 cm): tried, worse (seeds 4 6 10 failed), off
Z = np.array([0, 0, 1.0])


def _case_named(b: Bot, name: str):
    C = b.cloth(name)
    op, cl = C[CASE_OPEN_TOP].mean(axis=0), C[CASE_CLOSED].mean(axis=0)
    ax = (cl - op)[:2] / np.linalg.norm((cl - op)[:2])
    return C, op, cl, np.r_[ax, 0.0]


def _yaw_of(q) -> float:
    w, x, y, z = q
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def reachable(b: Bot, side: str, grasp, margin: float = 0.02) -> bool:
    """Can that hand put its grasp point here? Its shoulder, bent the most toward the bed, within an arm's length of
    the wrist (the fingers ~0.10 m past it). Without a stance in the frame (no robot): yes."""
    st = b.frame.get("stance")
    if not st:
        return True
    lean = np.radians(SC.ROBOT["lean_max_deg"])
    sh = np.asarray(st) + [SC.ROBOT["torso"] * np.sin(lean), (1 if side == "left" else -1) * SC.ROBOT["shoulder_dy"],
                           SC.ROBOT["torso"] * np.cos(lean)]
    return float(np.linalg.norm(np.asarray(grasp) - sh)) <= SC.ROBOT["arm"] + 0.10 - margin


def _front(b: Bot, ax) -> tuple[float, float] | None:
    """The pillow's leading end (toward the case): the heights of its underside and its top (m)."""
    p, q = b.body_pos("pillow1"), b.body_quat("pillow1")
    if p is None or q is None:
        return None
    Rm = np.zeros(9)
    w, x, y, z = q
    Rm = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                   [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                   [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    local_ax = Rm.T @ np.asarray(ax, float)
    end = np.sign(local_ax[1]) * PILLOW_HALF[1]           # the end of the pillow's length that points into the case
    lo = (p + Rm @ np.array([0, end, -PILLOW_HALF[2]]))[2]
    hi = (p + Rm @ np.array([0, end, PILLOW_HALF[2]]))[2]
    return float(lo), float(hi)


async def carry_steered(b: Bot, side: str, case: str, ax, dist: float) -> str:
    """Carry the held pillow `dist` along ax in 2 cm steps, steering its leading end's height between the case's lips
    as it goes: the underside R clear above the bottom lip, the top under the top lip (the start position decided
    between catching the lip and riding over the top layer when the tilt was fixed per stroke)."""
    n = max(1, int(round(dist / 0.02)))
    sg = 1.0 if ax[1] >= 0 else -1.0                      # pitch sign that raises the leading end (fingers on +y)
    for k in range(n):
        C = b.cloth(case)
        lip_bot = float(np.median(C[CASE_OPEN_BOT, 2]))
        lip_top = float(np.median(C[CASE_OPEN_TOP, 2]))
        f = _front(b, ax)
        if f is not None:
            lo, hi = f
            want = lip_bot + 0.012 + R["clear"]
            err = want - lo if lo < want else min(0.0, (lip_top - 0.01) - hi)   # > 0: raise the end, < 0: lower it
            pitch = float(np.clip(-b.tgt[side]["pitch"] * sg + np.degrees(err) * 1.5, -2.0, R["tilt_max"]))
            b.tgt[side]["pitch"] = -np.radians(pitch) * sg
        await b.move_for({side: b.tgt[side]["grasp"] + 0.02 * np.asarray(ax)}, 0.12)
        h = b.hand(side)
        if h.get("grip_limit") and (h.get("grip_force") or 0) > R["guard"] * h["grip_limit"]:
            return "force"
        if (h.get("reach") or {}).get("out", 0) > 0.995:
            return "reach"
    return "done"


def depth(b: Bot, case: str) -> float:
    """How far the pillow's leading end is past the case's opening, measured on the bottom layer's edge (m; < 0: not
    in). The control signal for the put-on: the slice score read 0.67 for a pillow a quarter in, under a top layer
    folded back over it."""
    C, op, cl, ax = _case_named(b, case)
    p = b.body_pos("pillow1")
    if p is None:
        return -1.0
    lip = np.median(C[CASE_OPEN_BOT], axis=0)
    return float(np.dot((p + ax * PILLOW_HALF[1] - lip)[:2], ax[:2]))


async def clear_other(b: Bot, side: str, at, near: float = 0.25):
    """The other hand, if it holds nothing and is within `near` of where this one is going, out of the way first: up
    and to its own side (as the person's free hand). With the hands colliding, a free hand left where it worked pushed
    the reaching one aside and it closed on nothing: the opening's re-pinch failed in 17 of 24 random rooms and the
    pillow's pick-up in 11 (20261104-2109; 9 and 3 with the hands passing through each other)."""
    other = "right" if side == "left" else "left"
    if b.tgt[other]["grip"]:
        return
    g = np.asarray(b.tgt[other]["grasp"], float)
    at = np.asarray(at, float)
    if np.linalg.norm((g - at)[:2]) >= near:
        return
    out = np.array([0.0, 1.0 if other == "left" else -1.0, 0.0])
    away = g + out * (near - float(np.dot((g - at)[:2], out[:2]))) + 0.10 * Z
    away[2] = max(away[2], at[2] + 0.12)
    await b.move({other: away})


async def take(b: Bot, side: str, at, want: tuple, mode: str = "auto", tries: int = 3, step=None) -> dict:
    """Come down on `at` and close; the grip detector says what the hand holds. Not one of `want`: let go, lift, move
    `step` (default: 3 cm further up) and try again."""
    step = np.zeros(3) if step is None else np.asarray(step, float)
    at = np.asarray(at, float)
    await clear_other(b, side, at)
    h = {}
    for k in range(tries):
        await b.move({side: at + 0.10 * Z}, lift=at[2] + 0.12)
        await b.move_for({side: at}, 0.4)
        h = await b.grip(side, mode=mode)
        if h.get("holding") in want:
            return h
        b.say(f"{side} got {h.get('holding') or 'nothing'} at {np.round(at, 3)}, wanted {'/'.join(want)}: again")
        await b.grip(side, False)
        at = at + (step if step.any() else 0.0) + (0.03 * Z if not step.any() else 0.0)
    return h


async def stroke(b: Bot, goals: dict, step: float | None = None, sec_per_10cm: float = 0.5) -> str:
    """Move the hands toward their goals in short steps (R stroke); stop early when a held grip pulls more than R guard
    of its limit (it would slip) or a hand is at its reach. Returns 'done', 'force' or 'reach'."""
    step = R["stroke"] if step is None else step
    start = {s: np.asarray(b.tgt[s]["grasp"], float) for s in goals}
    dist = max(float(np.linalg.norm(np.asarray(g) - start[s])) for s, g in goals.items())
    n = max(1, int(np.ceil(dist / step)))
    for k in range(1, n + 1):
        await b.move_for({s: start[s] + (np.asarray(g) - start[s]) * k / n for s, g in goals.items()},
                         sec_per_10cm * min(step, dist) / 0.10)
        for s in goals:
            h = b.hand(s)
            if h.get("grip_limit") and (h.get("grip_force") or 0) > R["guard"] * h["grip_limit"]:
                return "force"
            if (h.get("reach") or {}).get("out", 0) > 0.995:
                return "reach"
    return "done"


async def lift_out(b: Bot, case: str = "case1") -> bool:
    """The user's way to take a case off: take the case by its closed end and lift it, so the pillow slides out of the
    opening by its own weight; a little shake helps. Case-only grips (no stack: the pillow must stay free)."""
    C, op, cl, ax = _case_named(b, case)
    side = "left" if ax[1] > 0 else "right"            # the hand on the closed end's side (left is +y)
    other = "right" if side == "left" else "left"
    across = np.array([ax[1], -ax[0], 0.0])
    at = cl + Q["seam_out"] * ax + 0.01 * Z
    h = await take(b, side, at, ("case",), step=0.03 * ax)
    b.say(f"{side} on the closed end: {h.get('holding')} {h.get('cover_points')}")
    if h.get("holding") != "case":
        return False
    # the other hand on the closed end too, toward the robot (the near corner), if it gets a case-only grip
    near = cl + Q["seam_out"] * ax - across * 0.12 + 0.01 * Z
    h2 = await take(b, other, near, ("case",), tries=2, step=0.03 * ax)
    both = h2.get("holding") == "case"
    if not both:
        await b.grip(other, False)
        await b.move({other: b.tgt[other]["grasp"] + 0.12 * Z})
    hands = [side, other] if both else [side]
    # up in 10 cm steps, toward the robot a little (more reach up there), until the pillow is out
    top = BED_TOP + R["lift_to"]
    for k in range(12):
        if not both and k == 2:
            # the other hand could only get the case with the pillow in it (the case lies tight round the pillow,
            # and with the pillow against the closed end there is no case-only cloth beside the first hand: one
            # hand left the pillow half in, 11 of 24 random rooms, 20261104-1432). 20 cm up, the cloth beside the
            # first hand hangs free: take it there, both hands lift on
            g = np.asarray(b.tgt[side]["grasp"], float)
            h2 = await take(b, other, g - across * SC.ROBOT["hand_gap"] - 0.04 * Z, ("case", "hem"), tries=2,
                            step=-0.02 * Z)
            if h2.get("holding") in ("case", "hem"):
                both, hands = True, [side, other]
                b.say(f"{other} took the lifted case beside {side}")
            else:
                await b.grip(other, False)
        goals = {s: np.array([b.tgt[s]["grasp"][0] - 0.02, b.tgt[s]["grasp"][1], min(top, b.tgt[s]["grasp"][2] + R["stroke"])])
                 for s in hands}
        why = await stroke(b, goals)
        sc = b.score()
        b.say(f"lift {k + 1}: {why}, old case {sc.get('old_inside', sc.get('inside')):.2f}")
        if why == "force":
            # the grip near its limit: hold here and shake, so the pillow slides instead of the grip (letting go
            # dropped the case back over the pillow, 0.83 on, in swap seed 1)
            for _ in range(3):
                await b.move_for({s: b.tgt[s]["grasp"] - R["shake"] * Z for s in hands}, 0.15)
                await b.move_for({s: b.tgt[s]["grasp"] + R["shake"] * Z for s in hands}, 0.15)
            await b.wait(0.5)
            continue
        if all(b.tgt[s]["grasp"][2] >= top - 0.01 for s in hands):
            break
    for _ in range(4):                                       # shake: down-up 3 cm
        await b.move_for({s: b.tgt[s]["grasp"] - R["shake"] * Z for s in hands}, 0.15)
        await b.move_for({s: b.tgt[s]["grasp"] + R["shake"] * Z for s in hands}, 0.15)
    await b.wait(1.0)
    sc = b.score()
    b.say(f"lifted: old case {sc.get('old_inside', sc.get('inside')):.2f}, area {sc.get('old_area', sc.get('area'))}")
    return True


BED_EDGE_X = 0.90          # the mattress's edge on the robot's side (CaseScene's layout)
WORK_X = 0.28              # the prepared pillow's centre in front of the pelvis (CaseScene: 1.08 vs 0.80)


async def drop_aside(b: Bot, case: str = "case1"):
    """Put the held (old) case off the bed, beside the robot (it falls to the floor), and open the hands; then check
    that it is off (its middle past the bed's edge) and, if not, take it again by its point nearest the robot and drag
    it off (seed 3 of the swap: the dropped case lay across the bed by the pillow, and the put-on took it)."""
    holding = [s for s in HANDS if b.hand(s).get("holding")]
    # where to drop and drag to: behind the bed's edge, as far as the robot's own position allows (fixed in the room at
    # x 0.66 / 0.62, 14 / 18 cm behind the prepared pelvis, a robot that had stepped up to the bed could not reach back
    # there and the case landed on the bed's edge: 8 of 12 random rooms, 20261104-1353)
    st = b.frame.get("stance")
    px = float(st[0]) if st else 0.80
    drop_x, drag_x = max(BED_EDGE_X - 0.24, px - 0.10), max(BED_EDGE_X - 0.28, px - 0.12)
    for s in holding:
        sg = 1 if s == "left" else -1
        await b.move({s: np.array([drop_x, b.tgt[s]["grasp"][1] + sg * 0.15, BED_TOP + 0.40])})
        await b.grip(s, False)
    await b.wait(0.8)
    for k in range(3):
        C = b.cloth(case)
        if np.median(C[:, 0]) < BED_EDGE_X - 0.05:
            return True
        side = "left" if np.median(C[:, 1]) >= np.mean([b.frame["wrists"][s]["pos"][1] for s in HANDS]) else "right"
        near = C[np.argmin(C[:, 0])]                    # its point nearest the robot
        h = await take(b, side, near + 0.02 * Z, ("case", "hem"), mode="auto", tries=2)   # never with the pillow
        b.say(f"old case still on the bed ({np.median(C[:, 0]):.2f} m): {side} took {h.get('holding')}, dragging it off")
        if h.get("holding") not in ("case", "hem"):
            # only the case: holding the pillow (the take's last try), dragging dragged the pillow off the bed
            await b.grip(side, False)
            continue
        await stroke(b, {side: np.array([drag_x, b.tgt[side]["grasp"][1], BED_TOP + 0.30])})
        await b.grip(side, False)
        await b.wait(0.8)
    return bool(np.median(b.cloth(case)[:, 0]) < BED_EDGE_X - 0.05)


async def place_pillow(b: Bot, target, yaw: float, side: str = "right") -> bool:
    """Pick the pillow up (welded to one hand) and put it down at `target` (its centre, x y), its long axis at `yaw`
    (the user's tip: a pillow out of reach of the next stroke is picked up and moved)."""
    p, q = b.body_pos("pillow1"), b.body_quat("pillow1")
    if p is None:
        return False
    h = await take(b, side, p + (PILLOW_HALF[2] - 0.01) * Z, ("pillow",), mode="duvet", tries=2)
    if h.get("holding") != "pillow":
        await b.grip(side, False)
        b.say(f"could not take the pillow to move it (got {h.get('holding') or 'nothing'})")
        return False
    dyaw = (yaw - (_yaw_of(q) + np.pi / 2)) % np.pi        # its long axis is its local y
    dyaw = dyaw - np.pi if dyaw > np.pi / 2 else dyaw
    up = b.tgt[side]["grasp"] + 0.06 * Z
    await b.move_for({side: up}, 0.5)
    y0 = b.tgt[side]["yaw"]
    off = b.tgt[side]["grasp"][:2] - p[:2]
    c, s_ = np.cos(dyaw), np.sin(dyaw)
    dest = np.array([*(np.asarray(target[:2]) + [c * off[0] - s_ * off[1], s_ * off[0] + c * off[1]]), up[2]])
    n = 20
    for k in range(1, n + 1):
        b.tgt[side]["yaw"] = y0 + dyaw * k / n
        await b.move_for({side: up + (dest - up) * k / n}, 0.05)
    await b.move_for({side: dest - 0.05 * Z}, 0.5)
    await b.grip(side, False)
    b.tgt[side]["yaw"] = y0
    await b.move_for({side: b.tgt[side]["grasp"] + 0.12 * Z}, 0.4)
    b.say(f"pillow placed at {np.round(b.body_pos('pillow1'), 3)} (asked {np.round(target, 3)})")
    return True


async def stuff_strokes(b: Bot, case: str) -> bool:
    """Put `case` on the bare pillow in short strokes, as the person does: the hand nearer the case's opening pinches
    its top layer (mode top) and lifts a mouth; the other takes the pillow near its far end and pushes it in 10 cm a
    stroke while the mouth hand draws the case a few cm over it; both let go, the mouth is laid down and re-taken
    where it now is, again. Grips are checked (top-layer hem for the mouth, the pillow for the pusher)."""
    tilt, depths = R["carry_tilt"], []
    for k in range(int(R["strokes"])):
        C, op, cl, ax = _case_named(b, case)
        p = b.body_pos("pillow1")
        mouth_side = "left" if ax[1] > 0 else "right"        # the case lies past the pillow toward +y: left is nearer
        push_side = "right" if mouth_side == "left" else "left"
        mid = C[CASE_OPEN_TOP].mean(axis=0)
        if R["follow"] and b.frame.get("stance"):
            # step along the bed so the robot stands between the two hands' work (the opening, and the pillow's end
            # the pusher takes): at a fixed stance the hands sat at full reach 55-70 % of the time when the start was
            # moved 6 cm (PC batch 20261104-0255: 1/4)
            far_end = p - ax * (PILLOW_HALF[1] - R["push_in"])
            st, dy0 = b.frame["stance"], b.frame.get("stance_dy", 0.0)
            want = 0.5 * (mid[1] + far_end[1]) - (st[1] - dy0)
            if abs(want - dy0) > 0.03:
                await step_to(b, want)
        # fingers into the bed (+x), as the person pinches the hem from the front: along the bed (yaw pi/2, the
        # default) they pointed at the pushing hand, and with the hands colliding its forearm stopped on them (room 17:
        # ~1 cm a stroke, the left forearm on the right fingers in 331 of 440 blocked frames)
        b.tgt[mouth_side]["yaw"] = R["mouth_yaw"]
        h = await take(b, mouth_side, mid + 0.025 * Z, ("hem",), mode="top", tries=2, step=-0.02 * ax)
        if h.get("holding") != "hem":
            b.say("could not pinch the opening's top layer"); await b.grip(mouth_side, False)
        # a small mouth until the pillow's end is in and lies on the bottom layer (v2: a 15 cm lift raised the bottom
        # layer too, through the short side seams, and the pillow went under it)
        mh = R["mouth0"] if b.score().get("inside", 0) < 0.15 else R["mouth"]
        await b.move_for({mouth_side: np.array([*b.tgt[mouth_side]["grasp"][:2], BED_TOP + mh + PILLOW_HALF[2]])}, 0.5)
        lip_top = lip_bot = None
        if R["adapt"]:
            # measured, not assumed: open the mouth until its gap takes the pillow (R gap), then carry the pillow so
            # its underside clears the bottom layer's lip by R clear (a fixed 8 cm carry went over the top layer at
            # one start and a 5 cm one caught the lip at another)
            # the gap as the pillow is thick, 3 cm to spare (a fixed 14 cm, for the 11 cm foam pillow, sent the 15 cm
            # fluffy one over the top layer: inside 1.0 by its outline, 0.2 of its area covered)
            gap = max(R["gap"], 2 * PILLOW_HALF[2] + 0.03)
            for _ in range(6):
                Cn = b.cloth(case)
                lip_top, lip_bot = float(np.median(Cn[CASE_OPEN_TOP, 2])), float(np.median(Cn[CASE_OPEN_BOT, 2]))
                if lip_top - lip_bot >= gap or b.tgt[mouth_side]["grasp"][2] >= BED_TOP + R["mouth_max"] + PILLOW_HALF[2]:
                    break
                await b.move_for({mouth_side: b.tgt[mouth_side]["grasp"] + 0.02 * Z}, 0.2)
        # v2 (as the person: the hand carrying the pillow in holds its entering end): the pillow taken R lead behind the
        # case's opening (or its own entering end, if that is further back), that end lifted R lift_end so it rides
        # over the bottom layer's edge instead of shoving the case along the bed (v1: the case slid 19 cm ahead of a
        # 26 cm push), then carried R stroke in under the lifted top layer
        s_open = float(np.dot(op - p, ax[:2].tolist() + [0]))    # the opening along the axis, from the pillow's centre
        at_s = min(PILLOW_HALF[1] - 0.04, s_open - R["lead"])
        if R["carry"]:
            # v4: the pillow carried level, held near its far end and lifted carry_h clear of the bed, so it drags
            # neither the bed nor the case's bottom layer (pillow-on-case and case-on-bed friction are both 0.5: a
            # pillow pushed along the bed takes the bottom layer, and the case, with it). As far back as the pushing
            # hand reaches (in the swap, after the side-step, the far end was 0.45 m to its side: no grip at all)
            at_s = -PILLOW_HALF[1] + R["push_in"]
            while at_s < s_open - R["lead"] and not reachable(b, push_side, p + ax * at_s + Z * PILLOW_HALF[2]):
                at_s += 0.03
        press = R["press"] > 0
        if press:
            # the user's way for a fluffy pillow: the hand takes the pillow's entering end right behind the opening,
            # next to the hand holding the case, presses it down a little and goes into the case with it, fingers
            # first (the hand between the pillow and the top layer, which slides over it instead of being dragged)
            at_s = s_open - R["press_lead"]
        at = p + ax * max(at_s, -PILLOW_HALF[1] + 0.04) + Z * (PILLOW_HALF[2] - 0.01)
        if press:                                            # fingers into the case
            b.tgt[push_side]["yaw"] = float(np.arctan2(ax[1], ax[0]))
        elif R["carry"]:                                     # fingers along the case's axis, on the +y side
            b.tgt[push_side]["yaw"] = float(np.arctan2(ax[1], ax[0]) if ax[1] >= 0 else np.arctan2(-ax[1], -ax[0]))
        hp = await take(b, push_side, at, ("pillow",), mode="duvet", tries=2, step=-0.03 * ax)
        if R["carry"] and not press:
            # the leading end tilted up a little (the held pillow's free end droops otherwise): fingers stay along +y
            # (turned toward the leading end, the swap's left wrist went 10 cm further out than its reach), so the
            # pitch's sign follows which way the leading end points: fingers up if they point at it, down if not
            b.tgt[push_side]["pitch"] = -np.radians(tilt) * (1.0 if ax[1] >= 0 else -1.0)
        lift = R["carry_h"] if R["carry"] else R["lift_end"]
        if R["adapt"] and R["carry"] and lip_bot is not None and p is not None:
            under = p[2] - PILLOW_HALF[2]                        # the pillow's underside now
            lift = float(np.clip(lip_bot + 0.012 + R["clear"] - under, 0.02, 0.10))
            if lip_top is not None:                              # and its top under the top layer's lip
                lift = float(min(lift, max(0.02, lip_top - 0.01 - (p[2] + PILLOW_HALF[2]))))
        if press:
            lift = -R["press"]                                   # pressed down, not lifted
        b.carry_lift = lift
        await b.move_for({push_side: b.tgt[push_side]["grasp"] + lift * Z}, 0.3)
        cl0 = b.cloth(case)[CASE_CLOSED].mean(axis=0)
        if R["carry"] and R["steer"]:
            why = await carry_steered(b, push_side, case, ax, R["stroke"])
        else:
            # keep the pillow on the bed: the pushes go along the case, and a case lying turned walked the pillow
            # toward the robot until it fell over the edge (random rooms, seed 91037: 11 cm in 13 strokes, its near
            # side 6 cm over the edge). Each stroke takes the whole bundle back in by up to keep_in, both hands alike
            ext = PILLOW_HALF[0] * abs(ax[1]) + PILLOW_HALF[1] * abs(ax[0])     # the pillow's half-width across x
            # only once its near side is over the edge, and then 1 cm in (from a 2 cm margin, where the prepared
            # pillow lies, every stroke pulled the opening 4 cm sideways and the case never got past 25 %)
            over = BED_EDGE_X - (p[0] - ext)
            inward = float(np.clip(over + 0.01, 0.0, R["keep_in"]) if over > 0 else 0.0) * np.array([1.0, 0.0, 0.0])
            if inward[0] > 0.005:
                b.say(f"  {inward[0]:.3f} m back in from the bed's edge")
            why = await stroke(b, {push_side: b.tgt[push_side]["grasp"] + R["stroke"] * ax + inward,
                                   mouth_side: b.tgt[mouth_side]["grasp"] - R["draw"] * ax
                                   + (inward if h.get("holding") == "hem" else 0.0)})
        if why == "reach" and R["step_on_reach"] and b.frame.get("stance") is not None:
            # the work has moved past the hands' reach (the pillow and the case go along the bed as it fills): step
            # after it, a little at a time (seed 4: stuck at full reach from stroke 4, depth 0.14)
            await step_to(b, float(b.frame.get("stance_dy", 0.0)) + R["step_on_reach"] * (1 if ax[1] >= 0 else -1))
        slid = float(np.dot((b.cloth(case)[CASE_CLOSED].mean(axis=0) - cl0)[:2], ax[:2]))
        if R["unslide"] and slid > 0.02 and h.get("holding") == "hem":
            # the case went along with the pillow (its closed end moved): with the pillow held still, the mouth hand
            # pulls the case back that far, over the pillow (seed 6: the closed end slid 37 cm, depth stuck at 0.11)
            await stroke(b, {mouth_side: b.tgt[mouth_side]["grasp"] - min(slid, 0.12) * ax}, sec_per_10cm=0.8)
            b.say(f"  the case slid {slid:.3f} m: pulled back")
        await b.move_for({push_side: b.tgt[push_side]["grasp"] - b.carry_lift * Z}, 0.3)
        sc = b.score()
        depths.append(depth(b, case))
        if R["adapt"] and depths[-1] > 0.08 and (sc.get("area") or 0) < 0.1 and tilt > 4.0:
            # over the top layer (deep past the opening, no case under and over it): back out, carry lower
            b.say(f"  over the top layer (depth {depths[-1]:.3f}, area {sc.get('area')}): back out, tilt 4")
            hb = await take(b, push_side, b.body_pos("pillow1") + Z * (PILLOW_HALF[2] - 0.01), ("pillow",),
                            mode="duvet", tries=2)
            if hb.get("holding") == "pillow":
                await stroke(b, {push_side: b.tgt[push_side]["grasp"] - (depths[-1] + 0.05) * ax + 0.03 * Z})
                await b.grip(push_side, False)
                await b.move_for({push_side: b.tgt[push_side]["grasp"] + 0.10 * Z}, 0.3)
            tilt, depths = 4.0, []
            continue
        if R["adapt"] and len(depths) >= 3 and depths[-1] - depths[-3] < 0.02 and tilt < R["tilt_max"]:
            # stalled: the pillow's front catches the bottom layer inside the case; lift it more (4 deg: 4 of 6
            # starts, 8 deg: 5 of 7, neither all: the start decides, so the bot does)
            tilt = min(R["tilt_max"], tilt + 2.0)
            b.say(f"  depth stalled ({depths[-3]:.3f} -> {depths[-1]:.3f}): tilt {tilt:.0f} deg")
        b.say(f"stroke {k + 1}: mouth {h.get('holding')} {h.get('cover_points')}, push {hp.get('holding')}, {why}, "
              f"depth {depth(b, case):.3f} m, inside {sc.get('inside'):.2f} area {sc.get('area')}"
              + (f", gap {lip_top - lip_bot:.3f} carry {b.carry_lift:.3f}" if lip_top is not None else ""))
        await b.grip(push_side, False)
        b.tgt[push_side]["pitch"], b.tgt[push_side]["yaw"] = 0.0, np.pi / 2
        await b.move_for({push_side: b.tgt[push_side]["grasp"] + 0.12 * Z}, 0.3)
        await b.move_for({mouth_side: np.array([*b.tgt[mouth_side]["grasp"][:2], BED_TOP + R["lay"]])}, 0.5)
        await b.grip(mouth_side, False)
        await b.move_for({mouth_side: b.tgt[mouth_side]["grasp"] + 0.10 * Z}, 0.3)
        await b.wait(0.3)
        sc = b.score()
        if sc.get("success") or (sc.get("inside", 0) >= 0.95 and (sc.get("area") or 0) >= 0.8):
            break
        if R["hang_at"] and depth(b, case) >= R["hang_at"]:
            await hang(b, case)                              # the rest by the pillow's own weight
            if b.score().get("success"):
                break
        # the pillow pushed past the pusher's reach: pick it up and bring it back, with the case on it as it is
        p = b.body_pos("pillow1")
        if p is not None and (b.hand(push_side).get("reach") or {}).get("out", 0) > 0.95:
            b.say("pillow at the edge of reach")
    await b.wait(1.0)
    b.say("done:", "SUCCESS" if b.score().get("success") else "not yet")
    return bool(b.score().get("success"))


async def hang(b: Bot, case: str) -> bool:
    """The person's lift-and-shake / upright step, in order so the hands don't fight: one hand pinches the case
    together with the pillow R pin_in past the opening (a stack grip; mode duvet, or the opening's edge is taken
    instead) and lifts alone, its fingers turning down so the bundle hangs upright, closed end down; then the other
    takes the opening (case only), the pinching hand lets go and the pillow, held only by the case, slides down into
    it by its own weight; a shake; laid down away from the robot. (Lifting by the opening alone peeled the case off
    the lying pillow: 0.58 -> 0.)"""
    C, op, cl, ax = _case_named(b, case)
    near = "left" if ax[1] > 0 else "right"             # the hand on the case's side
    far = "right" if near == "left" else "left"
    p = b.body_pos("pillow1")
    lip = np.median(C[CASE_OPEN_TOP], axis=0)
    pin = lip + R["pin_in"] * ax
    pin[2] = (p[2] + PILLOW_HALF[2] + 0.012) if p is not None else pin[2]
    b.tgt[near]["yaw"] = float(np.arctan2(ax[1], ax[0]))  # fingers toward the closed end: pitching them down hangs it
    hs = await take(b, near, pin, ("stack",), mode="duvet", tries=3, step=0.03 * ax)
    b.say(f"hang: {near} {hs.get('holding')} at depth {depth(b, case):.3f}")
    if hs.get("holding") != "stack":
        await b.grip(near, False)
        b.tgt[near]["yaw"] = np.pi / 2
        return False
    top = BED_TOP + R["hang_to"]
    n = 8
    for k in range(1, n + 1):
        b.tgt[near]["pitch"] = np.radians(80) * k / n
        g = b.tgt[near]["grasp"]
        why = await stroke(b, {near: np.array([g[0] - 0.02, g[1], g[2] + (top - g[2]) / (n - k + 1)])},
                           sec_per_10cm=0.8)
        if why == "force":
            b.say(f"lift {k}: grip near its limit, slower")
    await b.wait(0.5)
    sc = b.score()
    b.say(f"upright: inside {sc.get('inside'):.2f} area {sc.get('area')}, depth {depth(b, case):.3f}")
    C, op, cl, ax2 = _case_named(b, case)
    mouth = np.median(C[CASE_OPEN_TOP + CASE_OPEN_BOT], axis=0)
    hh = await take(b, far, mouth + 0.01 * Z, ("hem",), mode="auto", tries=2, step=0.02 * Z)
    b.say(f"{far} on the opening: {hh.get('holding')}")
    if hh.get("holding") == "hem":
        await b.grip(near, False)                        # the pillow, held only by the case now, slides down into it
        await b.wait(1.5)
        for _ in range(4):
            await b.move_for({far: b.tgt[far]["grasp"] - R["shake"] * Z}, 0.15)
            await b.move_for({far: b.tgt[far]["grasp"] + R["shake"] * Z}, 0.15)
        await b.wait(1.0)
        b.tgt[near]["pitch"] = 0.0
        await b.move_for({near: b.tgt[near]["grasp"] + 0.05 * Z}, 0.3)
        sc = b.score()
        b.say(f"pillow let go in the hanging case: inside {sc.get('inside'):.2f} area {sc.get('area')}")
        hands = [far]
    else:
        hands = [near]
    # down until the closed end is on the bed, then over: the opening laid away from the robot (+x), low
    await stroke(b, {s: np.array([*b.tgt[s]["grasp"][:2], BED_TOP + 0.45]) for s in hands})
    await stroke(b, {s: b.tgt[s]["grasp"] + np.array([0.18, 0, -0.25]) for s in hands})
    for s in HANDS:
        await b.grip(s, False)
        b.tgt[s]["pitch"], b.tgt[s]["yaw"] = 0.0, np.pi / 2
    for s in HANDS:
        await b.move_for({s: b.tgt[s]["grasp"] + 0.12 * Z}, 0.3)
    await b.wait(1.0)
    sc = b.score()
    b.say(f"laid down: inside {sc.get('inside'):.2f} area {sc.get('area')} on_bed {sc.get('on_bed')}")
    return True


async def case_off_lift(b: Bot) -> bool:
    p = b.body_pos("pillow1")
    if p is not None:
        await approach(b, p[0])
    await lift_out(b, "case1")
    await drop_aside(b)
    await b.wait(1.0)
    b.say("done:", "SUCCESS" if b.score().get("success") else "not yet")
    return bool(b.score().get("success"))


async def withdraw(b: Bot, side: str, ax) -> None:
    """A hand that let go inside the case's opening slides back out of it (-ax, the way it came in, flat), then up."""
    C, op, cl, _ = _case_named(b, "case1")
    g = np.asarray(b.tgt[side]["grasp"], float)
    inside = float(np.dot((g - op)[:2], ax[:2]))       # how far past the opening (along the case) the hand is
    b.tgt[side].update(pitch=0.0)
    if inside > -0.03:
        await b.move_for({side: g - (inside + 0.08) * ax}, 0.4)
    await b.move_for({side: np.asarray(b.tgt[side]["grasp"], float) + 0.10 * Z}, 0.3)


async def case_off_reach(b: Bot, drop: bool = False) -> bool:
    """The person's way for a tight case (the user's video): one hand holds the case at its closed end, the other
    reaches in through the opening, fingers first, takes the pillow and pulls it out, 10 cm a stroke, letting go and
    taking it again further along each time (the user: 10 cm, re-grip, 10 cm more beats one long pull). The hands are
    chosen by where the opening is; the robot steps along the bed when the pillow comes out past its reach. The case
    is then dropped off the bed (drop_aside)."""
    p = b.body_pos("pillow1")
    if p is not None:
        await approach(b, p[0])
    C, op, cl, ax = _case_named(b, "case1")
    hold = "left" if ax[1] > 0 else "right"             # the closed end's side (left is +y)
    reach = "right" if hold == "left" else "left"
    across = np.array([ax[1], -ax[0], 0.0])
    hc = await take(b, hold, cl + Q["seam_out"] * ax + 0.01 * Z, ("case",), step=0.03 * ax)
    b.say(f"{hold} holds the closed end: {hc.get('holding')}")
    for k in range(16):
        sc = b.score()
        if (sc.get("inside") or 0) <= 0.1:
            break
        p = b.body_pos("pillow1")
        C, op, cl, ax = _case_named(b, "case1")
        end = p - ax * PILLOW_HALF[1]                   # the pillow's end toward the opening
        out = float(np.dot((end - op)[:2], -ax[:2]))   # how far that end sticks out of the opening (+: outside)
        if out > 0.06:
            # the bare part outside the opening: take it from above, firmly
            at = end + ax * min(out * 0.5, 0.10) + Z * (PILLOW_HALF[2] - 0.01)
            b.tgt[reach].update(yaw=np.pi / 2, pitch=0.0)
        else:
            # inside the opening, fingers first along the case, pitched down under the top layer
            at = end + ax * 0.06 + Z * (PILLOW_HALF[2] * 0.4)
            b.tgt[reach]["yaw"] = float(np.arctan2(ax[1], ax[0]))
            b.tgt[reach]["pitch"] = np.radians(Q["pitch"]) * (1.0 if ax[1] >= 0 else -1.0)
        # the pillow alone (with the case's top layer in the hand too, a pull drags the case along: foam pillow, room
        # 5002, ten strokes at the grip's limit); not that: 3 cm deeper and a little lower, again
        h = await take(b, reach, at, ("pillow",), mode="duvet", tries=3, step=0.03 * ax - 0.01 * Z)
        if h.get("holding") != "pillow":
            b.say(f"stroke {k + 1}: {reach} could not take the pillow ({h.get('holding') or 'nothing'})")
            await b.grip(reach, False)
            continue
        # the hands apart, 5 cm each: the pillow out one way, the case off the other (pulling the pillow the whole way
        # took it 0.7 m along the bed and off its foot end: fluffy pillow, room 5002)
        half = R["stroke"] / 2
        goals = {reach: np.asarray(b.tgt[reach]["grasp"], float) - half * ax + 0.01 * Z}
        if b.tgt[hold]["grip"]:
            goals[hold] = np.asarray(b.tgt[hold]["grasp"], float) + half * ax
        why = await stroke(b, goals)
        sc = b.score()
        b.say(f"stroke {k + 1}: {why}, pillow {sc.get('inside', 0):.2f} in the case, held {h.get('holding')}")
        await b.grip(reach, False)
        # out of the case before going up: lifted where it let go, a hand still inside lifted the top layer with it
        # (the user saw the hand under the case and the empty case puffed up at the end)
        await withdraw(b, reach, ax)
        if why == "reach" and b.frame.get("stance") is not None:
            await step_to(b, float(b.frame.get("stance_dy", 0.0)) - 0.10 * (1 if ax[1] >= 0 else -1))
    await b.grip(hold, False)
    await b.move_for({hold: np.asarray(b.tgt[hold]["grasp"], float) + 0.10 * Z}, 0.3)
    if drop and (b.score().get("inside") or 0) <= 0.1:   # the swap clears the old case away; the take-off alone need not
        await drop_aside(b)
    await b.wait(1.0)
    b.say("done:", "SUCCESS" if b.score().get("success") else "not yet")
    return bool(b.score().get("success"))


async def case_on_strokes(b: Bot) -> bool:
    p = b.body_pos("pillow1")
    if p is not None:
        await approach(b, p[0])
    return await stuff_strokes(b, "case1")


async def step_to(b: Bot, dy: float | None = None, dx: float | None = None):
    """Step along the bed to dy and toward it to dx (both from the start stance; None: stay), 5 cm at a time. A hand
    holding something stays where it is in the room; a free hand comes along with the body (left in the room, both
    ended up 50-75 cm to one side after a 40 cm step and the right arm had to cross the left to reach there). The scene
    limits dx (its pelvis 5-25 cm from the bed's edge)."""
    y0, x0 = float(b.frame.get("stance_dy", 0.0)), float(b.frame.get("stance_dx", 0.0))
    asked = (dy, dx)
    dy = y0 if dy is None else float(np.clip(dy, -SC.ROBOT["step_max"], SC.ROBOT["step_max"]))
    dx = x0 if dx is None else float(dx)
    n = max(1, int(np.ceil(max(abs(dy - y0), abs(dx - x0)) / 0.05)))
    for k in range(1, n + 1):
        iy, ix = (dy - y0) / n, (dx - x0) / n
        b.robot_dy, b.robot_dx = y0 + iy * k, x0 + ix * k
        for s in SC.HANDS:
            if not b.tgt[s]["grip"]:
                b.tgt[s]["grasp"] = np.asarray(b.tgt[s]["grasp"], float) + [ix, iy, 0]
        await b.wait(max(abs(iy), abs(ix)) / SC.ROBOT["step_speed"])
    await b.wait(0.3)
    got = (b.frame.get("stance_dy", 0.0), b.frame.get("stance_dx", 0.0))
    b.say(f"stepped to {got[0]:+.2f} m along, {got[1]:+.2f} m toward the bed (asked "
          f"{'-' if asked[0] is None else f'{asked[0]:+.2f}'}, {'-' if asked[1] is None else f'{asked[1]:+.2f}'})")


async def approach(b: Bot, x: float):
    """Step toward (or back from) the bed so a thing at x across it is as far in front of the pelvis as the prepared
    pillow is (WORK_X): the room's random stance put the robot 6-16 cm from the bed, and a pillow 50 cm in was out of
    reach from 15 cm back (random rooms, seed 4)."""
    st = b.frame.get("stance")
    if not st:
        return
    dx0 = float(b.frame.get("stance_dx", 0.0))
    want = float(x) - WORK_X - (st[0] - dx0)
    if abs(want - dx0) > 0.02:
        await step_to(b, dx=want)


async def case_swap(b: Bot) -> bool:
    """The whole job: the old case off by lifting it (the pillow slides out), dropped beside the robot; the pillow put
    back in line with the new case's opening if it landed elsewhere; then the new case on in short strokes."""
    b.skill = "take_off_case"                            # the phase, recorded with the demo (demo_rec) as the skill
    p = b.body_pos("pillow1")
    if p is not None:
        await approach(b, p[0])
    for attempt in range(2):
        await lift_out(b, "case1")
        await drop_aside(b)
        if (b.score().get("old_inside") or 0) <= 0.1:
            break
        b.say(f"the old case is still on ({b.score().get('old_inside')}): again")
    b.skill = "reposition"
    C, op, cl, ax = _case_named(b, "case2")
    # step along the bed so the new opening is where case_on's is from the robot (0.21 m to the side of the stance
    # centre, on the mouth hand's side): from the swap's start stance it was 0.31 m, beyond the mouth hand's reach
    st, dy0 = b.frame.get("stance"), b.frame.get("stance_dy", 0.0)
    if st:
        await step_to(b, float(op[1] - R["step_side"] * ax[1] - (st[1] - dy0)))
    C, op, cl, ax = _case_named(b, "case2")
    target = op - ax * (PILLOW_HALF[1] + 0.03)              # the pillow's end 3 cm short of the new opening
    # but its near side 3 cm in from the bed's edge: in line with a new case lying turned by the edge it hung over it,
    # and the strokes along the case walked it off (random rooms, seed 91037)
    ext = PILLOW_HALF[0] * abs(ax[1]) + PILLOW_HALF[1] * abs(ax[0])
    target[0] = max(target[0], BED_EDGE_X + 0.03 + ext)
    await approach(b, target[0])
    p = b.body_pos("pillow1")
    b.say(f"old case off: {b.score().get('old_inside')}; pillow at {np.round(p, 3) if p is not None else '?'}")
    off_line = abs(float(np.dot((p - target)[:2], [-ax[1], ax[0]]))) if p is not None else 1.0
    if p is None or np.linalg.norm(p[:2] - target[:2]) > 0.06 or off_line > 0.04 or p[2] > BED_TOP + PILLOW_HALF[2] + 0.04:
        await place_pillow(b, target, float(np.arctan2(ax[1], ax[0])), side="left" if ax[1] < 0 else "right")
    b.skill = "put_on_case"
    return await stuff_strokes(b, "case2")


STRATEGIES = {"case_on_started": case_on_started, "cover_on": cover_on, "cover_off": cover_off, "case_on": case_on,
              "case_off": case_off, "case_off_lift": case_off_lift, "case_on_strokes": case_on_strokes,
              "case_swap": case_swap, "case_off_reach": case_off_reach}
TASK_OF = {"case_off_lift": "case_off", "case_on_strokes": "case_on", "case_off_reach": "case_off"}   # strategies for another task


LOGS = HERE.parent / "household" / "data" / "teleop" / "bot_logs"


def _settings(strategy: str) -> dict:
    if strategy in ("case_off_lift", "case_on_strokes", "case_swap", "case_off_reach"):
        return R
    return S_ON if strategy == "case_on_started" else Q if strategy.startswith("case") else C_ON if strategy == "cover_on" else P


async def main_async(a):
    async with Bot(a.url) as b:
        for ep in range(a.episodes):
            await b.reset(a.task, None if a.seed is None else a.seed + ep)
            b.events = []
            eid = b.status.get("id")
            b.say(f"episode {ep + 1}: {a.task} ({a.strategy})")
            ok = await STRATEGIES[a.strategy](b)
            settings = dict(_settings(a.strategy))
            note = {"bot": "bot.py", "strategy": a.strategy, "settings": settings, "success": ok, "events": b.events[-60:]}
            # every episode, not only the successes: the failures are what the analysis learns from (analyze.py)
            LOGS.mkdir(parents=True, exist_ok=True)
            (LOGS / f"{eid}.json").write_text(json.dumps(note, indent=1))
            if a.save:
                await b.send({"type": "save", "tags": ["bot", "ok" if ok else "fail", a.task], "note": note})
                await asyncio.sleep(1.0)
                b.say("saved", eid)
            await asyncio.sleep(1.0)
    print("BATCH DONE", flush=True)          # trials.py waits for this line


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="ws://127.0.0.1:8799/ws")
    ap.add_argument("--task", default="cover_off", choices=sorted(SC.TASKS))
    ap.add_argument("--strategy", default=None, choices=sorted(STRATEGIES), help="default: the task's own")
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--seed", type=int, default=None, help="episode i starts from seed + i (default: a new random room"
                    " every episode; 0 is the prepared start). Variants compared side by side need the same seeds")
    ap.add_argument("--save", action="store_true", help="save every episode (tags bot + ok/fail), with the bot's notes")
    ap.add_argument("--set", nargs="*", default=[], help="strategy settings, e.g. mouth=0.35 hold_in=0.0")
    a = ap.parse_args()
    a.strategy = a.strategy or a.task
    for kv in a.set:
        k, v = kv.split("=")
        _settings(a.strategy)[k] = float(v)
    if ":8797" in a.url:
        sys.exit("not on :8797: that's the game people play on; use the demo server")
    asyncio.run(main_async(a))


if __name__ == "__main__":
    main()
