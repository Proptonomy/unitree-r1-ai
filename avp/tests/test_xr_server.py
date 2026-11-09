"""The Safari demo's server, as a real process over TLS with a self-signed certificate. No headset. With the simulator's Python:

    sim/household/.venv/bin/python avp/tests/test_xr_server.py

Both ways to the page (socket and plain requests), junk from the network, one guest after another, and Ctrl-C.
What a real Safari does with the certificate can only be seen on a headset; the page has to work either way.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

os.environ.setdefault("R1AI_G1_POLICY", "groot")
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "avp/mac"), str(ROOT / "sim/teleop"), str(ROOT / "sim/household")]

import numpy as np  # noqa: E402
import websockets  # noqa: E402
import xr_server as X  # noqa: E402

PORT = 5470
HTTPS = f"https://127.0.0.1:{PORT}"
TLS = ssl.create_default_context()
TLS.check_hostname = False
TLS.verify_mode = ssl.CERT_NONE


def get(path: str, data: bytes | None = None) -> tuple[int, bytes]:
    req = urllib.request.Request(HTTPS + path, data=data, method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req, context=TLS, timeout=5) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, b""


def status() -> dict:
    return json.loads(get("/status")[1])


def hand(x: float, y: float) -> list[float]:
    a = np.zeros((25, 7))
    a[:, 6] = 1
    a[:, :3] = [x, y, -0.35]
    a[1:, 2] -= np.linspace(0.02, 0.17, 24)
    return a.reshape(-1).round(4).tolist()


def pose(eye: float) -> bytes:
    return json.dumps({"type": "pose", "head": [0, eye, 0, 0, 0, 0, 1], "left": hand(-0.2, eye - 0.5), "right": hand(0.2, eye - 0.5)}).encode()


def drive(eye: float, seconds: float):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        assert get("/pose", pose(eye))[0] == 204
        time.sleep(0.02)


async def socket_works() -> tuple[str, str, bool]:
    async with websockets.connect(f"wss://127.0.0.1:{PORT}/ws", ssl=TLS, max_size=None) as ws:
        first = json.loads(await ws.recv())
        second = json.loads(await ws.recv())
        await ws.send(pose(1.7).decode())
        await asyncio.sleep(0.2)
        return first["type"], second["type"], status()["seen"]


def event_types(count: int) -> list[str]:
    with urllib.request.urlopen(HTTPS + "/events", context=TLS, timeout=5) as r:
        assert r.headers["Content-Type"].startswith("text/event-stream")
        kinds = []
        while len(kinds) < count:
            line = r.readline().decode().strip()
            if line.startswith("data: "):
                kinds.append(json.loads(line[6:])["type"])
    return kinds


# A relaxed left hand, joint positions from its wrist, ARKit's axes: the emulated headset's, close to EgoDex's real ones.
LEFT_HAND = np.array([
    (0, 0, 0), (0.038, -0.001, -0.03), (0.065, -0.002, -0.049), (0.092, 0.001, -0.068), (0.111, 0.002, -0.084),
    (0.029, 0.007, -0.03), (0.049, 0.037, -0.078), (0.065, 0.053, -0.108), (0.075, 0.058, -0.13), (0.083, 0.062, -0.15),
    (0.013, 0.01, -0.031), (0.028, 0.044, -0.08), (0.035, 0.066, -0.117), (0.039, 0.072, -0.143), (0.042, 0.078, -0.167),
    (-0.005, 0.014, -0.035), (0.008, 0.04, -0.081), (0.009, 0.062, -0.113), (0.011, 0.071, -0.138), (0.015, 0.078, -0.161),
    (-0.013, 0.012, -0.038), (-0.012, 0.031, -0.08), (-0.017, 0.048, -0.105), (-0.02, 0.053, -0.125), (-0.02, 0.059, -0.145),
])


def relaxed_hand(side: str, wrist: np.ndarray) -> tuple[np.ndarray, bool]:
    a = np.zeros((27, 7))
    a[:, 6] = 1
    a[:25, :3] = wrist + LEFT_HAND * (1 if side == "left" else [-1, 1, 1])
    a[25:] = a[0]       # no forearm, as in WebXR
    return a, True


def small_circles(hint: float) -> dict:
    """Hands making small circles in front of a standing person, no forearm. Left to itself the arm folds up to its elbow limit."""
    import g1_live as L
    import retarget as RT
    was = L.ArmIK.HINT_W, L.ArmIK.POSTURE_W
    L.ArmIK.HINT_W, L.ArmIK.POSTURE_W = hint, was[1] if hint else 0.0
    try:
        m = L.G1Mirror(RT.Geometry(), anchor="head")
        m.settle()
        head = np.array([0, 1.45, 0, 0, 0, 0, 1.0])
        worst = 0.0
        for i in range(int(12 / 0.02)):
            a = i * 0.02 / 0.8
            hands = {"left": relaxed_hand("left", np.array([-0.33 - 0.08 * np.cos(a), 1.0 + 0.1 * np.sin(a), -0.26])),
                     "right": relaxed_hand("right", np.array([0.33 + 0.08 * np.cos(a), 1.0 + 0.1 * np.sin(a), -0.26]))}
            m.step(head, hands)
            if i * 0.02 > 2:
                worst = max(worst, m.err[-1]["left"], m.err[-1]["right"])
        return {"worst_after_2s": round(worst, 3), "tilt": round(m.max_tilt, 1)}
    finally:
        L.ArmIK.HINT_W, L.ArmIK.POSTURE_W = was


def test_arm_without_forearm():
    import g1_live as L
    fixed, free = small_circles(L.ArmIK.HINT_W), small_circles(0.0)
    print("without a forearm, relaxed elbow:", fixed, " free elbow:", free)
    assert fixed["worst_after_2s"] < 0.08 and fixed["tilt"] < 6, fixed
    assert free["worst_after_2s"] > 0.12, f"this motion no longer shows the fault, so it no longer tests the fix: {free}"


class Guest:
    """A person in the house, steering a hand onto something by eye: the page's poses, into the session, no sockets."""

    def __init__(self, session, eye=1.65):
        self.s, self.eye = session, eye
        self.at = {"left": np.array([-0.3, 1.15, -0.3]), "right": np.array([0.3, 1.15, -0.3])}
        self.pinch = {"left": False, "right": False}

    def tick(self, seconds=0.02):
        for _ in range(max(1, int(seconds / 0.02))):
            m = {"head": [0, self.eye, 0, 0, 0, 0, 1]}
            for side in self.at:
                j = relaxed_hand(side, self.at[side])[0]
                if self.pinch[side]:
                    j[4, :3] = j[9, :3]
                m[side] = j[:25].round(4).reshape(-1).tolist()
            self.s.receive(m)
            self.s.tick()

    def grasp(self, side):
        h = self.s.mirror.hands
        return self.s.mirror.d.site_xpos[h.pinch.site[side]].copy()

    def steer(self, side, world_point, seconds=6.0):
        """Eyes on the hand and the thing: move the hand towards it. Robot faces +y here: +y is ahead, +x the right."""
        for _ in range(int(seconds / 0.1)):
            e = world_point - self.grasp(side)
            self.at[side] = self.at[side] + 0.25 * np.array([e[0], e[2], -e[1]])
            self.tick(0.1)
        return float(np.linalg.norm(world_point - self.grasp(side)))


def test_house():
    import mujoco
    s = X.Session(None, in_house=True)
    m, d = s.mirror.m, s.mirror.d
    body = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)  # noqa: E731
    # Walls, floor and counters reach the page: a visual-only geom on the world body once hid them all.
    drawn = [g for g in s.scene["geoms"] if g["body"] == -1]
    assert len(drawn) > 30, len(drawn)
    assert s.scene["flex"], "the sheet isn't drawn"
    # The sheet, the pillow, the sponge and the laundry can each be taken, carried and dropped, from where the robot stands.
    def take(room, side, what, carry):
        if room != s.station:
            s.station = s.wanted = room
            s.tick()
        g = Guest(s)
        b = body(what)
        start = d.xpos[b].copy()
        if what == "sheet":
            verts = np.array([body(f"sheet_{k}") for k in range(m.flex_vertnum[0])])
            # the part of the sheet nearest the hand that isn't under the pillow: a pinch beside the pillow rightly takes the pillow
            pillow = d.xpos[body("pillow")]
            clear = verts[np.abs(d.xpos[verts][:, 0] - pillow[0]) > 0.55]
            aim = d.xpos[clear[np.argmin(np.linalg.norm(d.xpos[clear] - g.grasp(side), axis=1))]].copy()
            before = d.xpos[verts].copy()
        else:
            aim = start + [0, -0.03, 0.04]
        off = g.steer(side, aim)
        g.pinch[side] = True
        g.tick(0.3)
        held = s.mirror.hands.holding[side]
        g.steer(side, np.array(carry), 3.0)
        if what == "sheet":
            moved = float(np.linalg.norm(d.xpos[verts] - before, axis=1).max())
        else:
            moved = float(np.linalg.norm(d.xpos[b] - start))
        g.pinch[side] = False
        g.tick(1.5)
        print(f"{room}: {side} hand {off * 100:.0f} cm from the {what}, holding {held}, moved it {moved * 100:.0f} cm, falls {s.resets}, tilt {s.mirror.max_tilt:.0f}")
        assert held == what, (what, held, off)
        assert moved > 0.1, (what, moved)
    st = s.stations["bedroom"]
    take("bedroom", "left", "sheet", [st.x - 0.25, st.y + 0.15, 1.0])
    take("bedroom", "right", "pillow", [st.x + 0.42, st.y + 0.05, 0.95])
    st = s.stations["kitchen"]
    take("kitchen", "right", "sponge", [st.x - 0.15, st.y + 0.3, 0.96])
    st = s.stations["stairs"]
    take("stairs", "right", "laundry", [st.x + 0.0, st.y + 0.5, 0.75])
    assert s.resets == 0
    # A new person, or the operator's button: the house as it was.
    s.mirror.new_person()
    assert s.mirror.hands.holding == {"left": None, "right": None}
    print("house ok")


def test_robot_mesh():
    """The robot's meshes reach the page whole. At 6 mm of vertex clustering a finger link came out with no triangles at all."""
    import base64
    import mujoco
    import g1_live as L
    import stream
    s = X.Session(None, in_house=True)
    layers = dict(s.stage_layers)
    robot = layers["robot"]
    m = L.build_scene(True)
    shown = {int(m.geom_dataid[g]) for g in range(m.ngeom) if m.body_rootid[m.geom_bodyid[g]] == m.body("pelvis").id and m.geom_group[g] < 3 and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH}
    assert set(robot.doc["meshes"]) == {str(i) for i in shown}, "every robot mesh, and nothing else"
    assert all("n" in v and v["nf"] > 0 for v in robot.doc["meshes"].values())
    for mesh in robot.doc["meshes"].values():
        verts, normals, tris = (base64.b64decode(mesh[k]) for k in "vnf")
        assert len(verts) // 6 == len(normals) // 3 and len(tris) // 6 == mesh["nf"]
        assert np.frombuffer(tris, np.uint16).max() < len(normals) // 3
    plain = sum(len(x.plain) for x in layers.values()) / 1e6
    zipped = sum(len(x.gz) for x in layers.values()) / 1e6
    print(f"scene {plain:.2f} MB, {zipped:.2f} gzipped, in {len(layers)} layers: " + ", ".join(f"{k} {len(x.gz) / 1e6:.2f}" for k, x in layers.items()))
    assert plain < 12 and zipped < 7, (plain, zipped)
    # Left alone, the household web app's scene has none of this.
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    assert not any("n" in v for v in stream.scene(m, d)["meshes"].values())


def test_addresses():
    got = X.headset_addresses(["10.0.13.8", "169.254.1.2", "192.168.64.1", "100.116.98.79", "172.20.10.2", "192.168.2.1"])
    assert got == ["10.0.13.8", "172.20.10.2", "192.168.2.1"], got


def test_server():
    server = subprocess.Popen([sys.executable, str(ROOT / "avp/mac/xr_server.py"), "--port", str(PORT)], stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True)
    try:
        for _ in range(100):
            try:
                status()
                break
            except (urllib.error.URLError, ConnectionError):
                time.sleep(0.2)
        code, scene = get("/scene")
        manifest = json.loads(scene)
        assert code == 200 and manifest["type"] == "scene"
        for layer in manifest["layers"]:
            code, doc = get("/layer/" + layer["key"])
            assert code == 200 and isinstance(json.loads(doc)["geoms"], list), layer
        print(f"scene {sum(x['plain'] for x in manifest['layers']) / 1e6:.2f} MB, {sum(x['bytes'] for x in manifest['layers']) / 1e6:.2f} gzipped")

        # Both ways to the page
        assert asyncio.run(socket_works()) == ("scene", "frame", True) or status()["seen"]
        assert "frame" in event_types(5)
        time.sleep(0.3)
        assert status()["pages"] == 0, "a closed page stays subscribed"

        # Junk from the network does nothing
        for junk in (b"not json", b"[1,2]", b'{"head":"x"}', b'{"head":[1,2]}', b'{"head":[0,1,0,0,0,0,"a"]}',
                     b'{"head":[0,1,0,0,0,0,1],"left":["x"]}', b'{"head":[NaN,1,0,0,0,0,1]}'):
            assert get("/pose", junk)[0] in (204, 400), junk
        assert get("/status")[0] == 200

        # A tall guest ducks: that is a crouch. The next, shorter guest is not ducking.
        drive(1.8, 1.0)
        drive(1.45, 3.0)
        ducked = status()["crouch_m"]
        assert ducked > 0.1, f"a person going down should crouch the robot: {ducked}"
        time.sleep(X.NEW_PERSON_S + 0.5)
        drive(1.45, 2.0)
        s = status()
        assert s["people"] == 1 and s["crouch_m"] < 0.01, s
        # and they are followed, from where they stand
        assert s["seen"] and s["wrist"]["left"] and s["wrist"]["right"], s
        # A gap below the limit is the same person
        time.sleep(1.0)
        drive(1.45, 0.5)
        assert status()["people"] == 1
        assert status()["resets"] == 0
    finally:
        server.send_signal(signal.SIGINT)
        t = time.monotonic()
        try:
            out, _ = server.communicate(timeout=8)
        except subprocess.TimeoutExpired:
            server.kill()
            raise AssertionError("Ctrl-C did not stop the server") from None
    print(f"stopped {time.monotonic() - t:.1f} s after Ctrl-C")
    assert "Traceback" not in out, out
    assert "starts over" in out, out


if __name__ == "__main__":
    test_addresses()
    test_robot_mesh()
    test_arm_without_forearm()
    test_house()
    test_server()
    print("ok")
