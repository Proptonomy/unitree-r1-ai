"""Worlds, tasks, and who may see them, on the Safari route. With the simulator's Python:

    sim/household/.venv/bin/python avp/tests/test_worlds.py

No headset and no browser here (avp/tests/web/ has those). A real attempt runs through Session as the page drives it: tasks-train's scripted player sends what a page would send.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("R1AI_G1_POLICY", "groot")
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "avp/mac"), str(ROOT / "avp/tests"), str(ROOT / "avp/training"), str(ROOT / "sim/teleop"), str(ROOT / "sim/household")]

import numpy as np  # noqa: E402
import xr_server as X  # noqa: E402
import xr_worlds as XW  # noqa: E402

CF = [(b"cf-connecting-ip", b"203.0.113.9"), (b"host", b"x.trycloudflare.com")]


def test_private_means_private():
    """A world nobody marked counts as a real place. Anything forwarded is turned away from one, a tunnel's page isn't told of one, and it can't be switched to."""
    with tempfile.TemporaryDirectory() as tmp:
        for wid, kind in (("real", "floorplan"), ("scanned", "scan"), ("unmarked", None), ("made", "synthetic")):
            (Path(tmp) / wid).mkdir()
            doc = {"format": 1, "id": wid, "name": wid.title()}
            if kind:
                doc["kind"] = kind
            (Path(tmp) / wid / "world.json").write_text(json.dumps(doc))
        (Path(tmp) / "_previews").mkdir()
        (Path(tmp) / "wrong").mkdir()
        (Path(tmp) / "wrong" / "world.json").write_text(json.dumps({"format": 1, "id": "other"}))
        w = XW.catalog(tmp)
        assert set(w) == {"floor", "apartment", "real", "scanned", "unmarked", "made"}, set(w)
        assert w["real"].private and w["scanned"].private and w["unmarked"].private
        assert not w["made"].private and not w["apartment"].private and not w["floor"].private
    g = XW.Gate((5450, 5451))
    assert g.refusal(CF, "127.0.0.1") is None, "no private world loaded yet"
    g.private = True
    assert g.refusal(CF, "127.0.0.1"), "a tunnel's client connects from localhost: its headers give it away"
    assert g.refusal([(b"x-forwarded-for", b"1.2.3.4")], "127.0.0.1")
    assert g.refusal([], "8.8.8.8"), "from outside"
    assert g.refusal([], "100.100.1.1"), "tailscale reaches outside the room"
    assert g.refusal([], "192.168.1.20") is None and g.refusal([], "10.0.0.3") is None and g.refusal([], "172.20.10.2") is None and g.refusal([], "127.0.0.1") is None
    # Tunnels on this machine
    line = "/opt/homebrew/bin/cloudflared tunnel --no-autoupdate --url https://localhost:5450 --no-tls-verify"
    assert XW.running_tunnels(f"/bin/zsh\n{line}\ngrep cloudflared\n") == [line]
    assert g.may_load_private([line]), "a tunnel to this very server"
    assert g.may_load_private(["cloudflared tunnel --url http://localhost:9000"]) is None, "another tunnel only warns"
    assert g.watch([line]) and g.blocked
    assert g.refusal([], "192.168.1.20") and g.refusal(CF, "127.0.0.1") and g.refusal([], "127.0.0.1") is None, "only this Mac now"
    print("private ok")


def test_gate_at_the_door():
    """The real app with a private world loaded, asked as a tunnel and as the LAN would. No sockets: the ASGI calls."""
    import asyncio

    class Session:
        def status(self):
            return {"ok": 1}
    gate = XW.Gate((5450, 5451))
    gate.private = True
    seen = []

    async def app(scope, receive, send):
        seen.append(scope["through_tunnel"])
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    async def call(headers, host, kind="http"):
        out = []

        async def send(m):
            out.append(m)

        async def receive():
            return {"type": "http.request"}
        await XW.GateMiddleware(app, gate)({"type": kind, "headers": headers, "client": (host, 1234)}, receive, send)
        return out
    assert asyncio.run(call(CF, "127.0.0.1"))[0]["status"] == 403
    assert asyncio.run(call(CF, "127.0.0.1", "websocket"))[0]["type"] == "websocket.close"
    assert asyncio.run(call([], "192.168.1.20"))[0]["status"] == 200 and seen == [False]
    print("gate ok")


def test_packed_hands():
    """What a page sends, 16-bit, comes out as the numbers it started as. Junk comes out as no hand."""
    import base64
    import test_xr_server as T
    j = T.relaxed_hand("left", np.array([-0.3, 1.2, -0.3]))[0]
    a = np.array(j[:25])
    a[:, :3] = np.round(a[:, :3] * 1000)
    a[:, 3:] = np.round(a[:, 3:] * 32767)
    got, ok = X.to_arkit(base64.b64encode(a.astype("<i2").tobytes()).decode())
    assert ok and np.abs(got[:25, :3] - j[:25, :3]).max() < 0.001 and np.abs(got[:25, 3:] - j[:25, 3:]).max() < 1e-4
    for junk in ("", "not base64!!", base64.b64encode(b"short").decode(), 7, [1, 2]):
        try:
            assert X.to_arkit(junk)[1] is False, junk
        except TypeError:
            pass
    print("packed ok")


def test_baked_visual():
    """A version 2 visual.g1h, written here: its uvs, its materials, its textures, and what moves left out."""
    import struct
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "w"
        folder.mkdir()
        (folder / "world.json").write_text(json.dumps({"format": 1, "id": "w", "name": "W", "kind": "floorplan"}))
        v = np.array([[0, 0, -1], [1, 0, -1], [1, 2, -1]], "<f4")
        n = np.array([[0, 1, 0]] * 3, "<f4")
        uv = np.array([[0, 0], [1, 0], [1, 0.5]], "<f4")
        f = np.array([[0, 1, 2]], "<u4")
        png = b"\x89PNG fake"
        groups = [{"name": "wall", "kind": "wall", "rgba": [1, 1, 1, 1], "roughness": 0.9, "metallic": 0, "vertices": 3, "triangles": 1, "uv": True, "texture": 0, "unlit": True, "culling": "back"},
                  {"name": "pillow", "kind": "prop", "rgba": [1, 1, 1, 1], "roughness": 0.9, "metallic": 0, "vertices": 3, "triangles": 1, "uv": True, "texture": 0}]
        head = json.dumps({"version": 2, "groups": groups, "triangles": 2, "baked": True, "probe": 0, "probeExponent": 1, "textures": [{"name": "a", "width": 1, "height": 1, "mips": True, "bytes": len(png)}], "wallHeight": 2.4}).encode()
        head += b" " * (-len(head) % 4)
        with open(folder / "visual.g1h", "wb") as fh:
            fh.write(b"G1HS" + struct.pack("<II", 2, len(head)) + head)
            for _ in groups:
                fh.write(v.tobytes() + n.tobytes() + uv.tobytes() + f.tobytes())
            fh.write(png)
        world = XW.catalog(tmp)["w"]
        assert world.private
        layer = XW.visual_layer(world)
        assert layer.private and [g["mesh"] for g in layer.doc["geoms"]] == ["wall"], "a prop moves, and is drawn from the simulation"
        g = layer.doc["geoms"][0]
        assert g["texture"] == 0 and g["unlit"] and g["culling"] == "back" and layer.doc["baked"] and layer.texture(0) == png and layer.texture(1) is None
        header, read, _ = XW.read_visual(world.visual)
        assert np.allclose(read[0][1][0], [0, 1, 0]), "RealityKit's -z is MuJoCo's y"
        assert np.allclose(read[0][1][2], [1, 1, 2]), "and its y is z"
    print("baked ok")


def session(tmp) -> X.Session:
    return X.Session(None, in_house=True, recordings=tmp)


def page_message(head, hands, who="desktop") -> dict:
    """What a page sends: 25 joints, and null for a hand it hasn't got."""
    m = {"type": "pose", "who": who, "head": np.round(head, 4).tolist()}
    for side in ("left", "right"):
        j, ok = hands.get(side, (None, False))
        m[side] = np.round(np.asarray(j)[:25], 4).reshape(-1).tolist() if ok and j is not None else None
    return m


def test_menu_and_switching():
    with tempfile.TemporaryDirectory() as tmp:
        s = session(tmp)
        menu = s.menu()
        assert menu["world"] == "apartment" and menu["robot"] == "g1"
        assert {"floor", "apartment"} <= {w["id"] for w in menu["worlds"]}
        assert len(menu["tasks"]) >= 7 and "wipe_counter" in {t["id"] for t in menu["tasks"]}
        assert not any(w["private"] for w in s.menu(tunnel=True)["worlds"]), "a tunnel's page isn't told of private worlds"
        # Junk gets a reason, and nothing happens
        for bad in ({"world": "nowhere"}, {"robot": "t800"}, {"task": "nope"}, {"station": "moon"}, {"world": 7}, "x"):
            assert s.select(bad), bad
        assert not s.want
        keep = s.stage_layers
        robot_key = dict(keep)["robot"].key
        world_key = dict(keep)["world"].key
        # A task changes the props and nothing else: the page has the rest
        assert s.select({"task": "sweep_crumbs"}) is None
        s.tick()
        now = dict(s.stage_layers)
        assert s.task["id"] == "sweep_crumbs" and s.run_task.phase == "waiting"
        assert now["robot"].key == robot_key and now["world"].key == world_key and now["props"].key != dict(keep)["props"].key
        assert len(now["props"].gz) < 100_000, len(now["props"].gz)
        assert s.manifest()["task"]["goals"], "the page draws where it has to end up"
        # A target that moves per seed: what's scored and drawn is where it went in this attempt
        moved = next((t for t in s.tasks.values() if t.get("moved")), None)
        if moved:
            s.select({"task": moved["id"]})
            s.tick()
            assert s.run_task.task["success"]["region"]["center"] == s.mirror.task["success"]["region"]["center"], "scored where the target isn't"
            assert s.manifest()["task"]["goals"][0]["center"] == s.mirror.task["success"]["region"]["center"], "drawn where the target isn't"
        assert s.select({"world": "floor", "task": None}) is None
        s.tick()
        assert s.world.id == "floor" and s.task is None and s.run_task is None
        assert s.select({"world": "apartment"}) is None
        s.tick()
        assert s.stations and s.world.id == "apartment"
        assert s.select({"station": "kitchen"}) is None
        s.tick()
        assert s.station == "kitchen" and abs(s.mirror.home[0] - 5.25) < 1e-6
    print("menu ok")


def test_r1():
    """The R1 on the same path: it stands with arms moving, its recording reads back. Offered only where its physics is built."""
    import time
    import test_xr_server as T
    import xr_tasks as XT
    XT.training_scene()
    import recording as R
    worlds = XW.catalog()
    pkg = next((w for w in worlds.values() if w.physics("r1") and w.doc.get("tasks")), None)
    if pkg is None:
        print("no world with the R1 built: skipped")
        return
    with tempfile.TemporaryDirectory() as tmp:
        s = X.Session(None, world=pkg.id, recordings=tmp, worlds=worlds)
        assert "r1" in {r["id"] for r in s.menu()["robots"]}
        assert s.select({"robot": "r1"}) is None
        s.tick()
        assert s.robot == "r1" and s.last_error == "", s.last_error
        assert {g["body"] for g in dict(s.stage_layers)["robot"].doc["geoms"]} >= {"pelvis", "left_elbow_link"}
        assert all("n" in v for v in dict(s.stage_layers)["robot"].doc["meshes"].values())
        for i in range(250):
            hand = lambda side, x: T.relaxed_hand(side, np.array([x, 1.1 + 0.08 * np.sin(i * 0.05), -0.25]))[0][:25].round(4).reshape(-1).tolist()  # noqa: E731
            s.receive({"head": [0, 1.5, 0, 0, 0, 0, 1], "left": hand("left", -0.25), "right": hand("right", 0.25)})
            s.tick()
        assert s.resets == 0 and not s.mirror.fell(), "it stands, arms moving"
        print(f"R1: stood 5 s with moving arms, tilt {s.mirror.max_tilt:.1f}, wrist {100 * float(np.median([max(r['left'], r['right']) for r in s.mirror.err[-100:]])):.0f} cm")
        task = next(t for t in s.tasks.values() if not t.get("library"))
        s._enter(s.world, "r1", {**task, "seconds": 2.0})
        run = s.run_task
        ticks = 0
        while run.phase != "done" and ticks < 2000:
            s.receive({"head": [0, 1.5, 0, 0, 0, 0, 1], "left": None, "right": None})
            s.tick()
            ticks += 1
            if run.phase in ("waiting", "countdown"):
                time.sleep(0.01)
        folder = Path(run.result["folder"])
        assert json.loads((folder / "meta.json").read_text())["robot"] == "r1"
        problems = R.validate(folder)
        assert not problems, problems
        # A world without it built takes the G1 instead of failing
        without = next((w.id for w in worlds.values() if not w.physics("r1")), None)
        if without:
            assert s.select({"world": without, "robot": "r1"}), "not offered there"
            assert s.select({"world": without}) is None
            s.tick()
            assert s.robot == "g1" and s.world.id == without, s.robot
    print("r1 ok")


def test_attempt_through_the_session():
    """A real attempt, through receive() and tick() as the page has it: the scripted player sends poses, the task is scored and timed, and the recording reads back valid."""
    import xr_tasks as XT
    XT.training_scene()
    import recording as R
    import scripted as B
    with tempfile.TemporaryDirectory() as tmp:
        s = session(tmp)
        s.select({"task": "sweep_crumbs"})
        s.tick()
        player = B.Player(s.mirror, 3, tremor=0.5)
        run = s.run_task
        ticks = 0
        s.receive(page_message(player.person.head() if hasattr(player, "person") else np.array([0, 1.5, 0, 0, 0, 0, 1.0]), {}))
        # the countdown, on a clock: the person stands waiting
        head0 = None
        while run.phase in ("waiting", "countdown") and ticks < 400:
            s.receive(page_message(np.array([0, 1.5, 0, 0, 0, 0, 1.0]), {}, "desktop"))
            s.tick()
            ticks += 1
            import time
            time.sleep(0.01)
        assert run.phase == "running", run.phase
        while run.phase == "running" and ticks < 8000:
            head, hands = player.next_input()
            s.receive(page_message(head, hands))
            s.tick()
            ticks += 1
        r = run.result
        print("attempt:", {k: r[k] for k in ("success", "reason", "seconds", "counted", "needed", "total", "who")})
        assert r["reason"] in ("passed", "time", "fell")
        assert r["who"] == "desktop_stand_in"
        folder = Path(r["folder"])
        assert folder.parent.parent.name == "synthetic_apartment" and folder.parent.name == "sweep_crumbs", folder
        meta = json.loads((folder / "meta.json").read_text())
        assert meta["person"] == "desktop_stand_in" and "Keyboard" in meta["note"], meta["note"]
        problems = R.validate(folder)
        assert not problems, problems
        snap = s.task_snapshot()
        assert snap["result"]["saved"] and snap["phase"] == "done"
        # Again: the next attempt, its own folder, starting over
        s.select({"again": True})
        s.tick()
        assert s.run_task is not run and s.run_task.phase == "waiting" and s.task["id"] == "sweep_crumbs"
    print("attempt ok")


def test_package_task():
    """A world package's own task, on its own physics."""
    worlds = XW.catalog()
    pkg = worlds.get("apartment")
    if pkg is None or not pkg.physics("g1"):
        print("no package of the apartment here: skipped")
        return
    with tempfile.TemporaryDirectory() as tmp:
        s = X.Session(None, world="apartment", recordings=tmp)
        ids = [t["id"] for t in s.tasks.values() if not t.get("library")]
        assert ids, "world.json's tasks are on the menu"
        s.select({"task": ids[0]})
        s.tick()
        assert s.task["id"] == ids[0] and s.run_task.phase == "waiting", s.last_error
        assert s.mirror.m.opt.timestep and type(s.mirror).__name__ == "TaskMirror"
        for _ in range(120):
            s.receive({"head": [0, 1.5, 0, 0, 0, 0, 1], "left": None, "right": None})
            s.tick()
        assert s.resets == 0 and not s.mirror.fell(), "it stands, on the package's physics"
        # Rooms, in free play
        s.select({"task": None})
        s.tick()
        rooms = list(s.stations)
        assert rooms and s.task is None, rooms
        s.select({"station": rooms[-1]})
        s.tick()
        assert s.station == rooms[-1] and not s.mirror.fell()
    print("package ok")


def test_package_recording():
    """A timed-out attempt in a world package, recorded and read back against that package's physics. The same for a real plan's if there is one, in a temporary folder: a real place's
    recording stays on this Mac."""
    import time
    import xr_tasks as XT
    XT.training_scene()
    import recording as R
    worlds = XW.catalog()
    ids = [w.id for w in worlds.values() if w.physics("g1") and w.doc.get("tasks")]
    for world_id in ids[:2]:
        with tempfile.TemporaryDirectory() as tmp:
            s = X.Session(None, world=world_id, recordings=tmp, worlds=worlds)
            task = next(t for t in s.tasks.values() if not t.get("library"))
            s.tasks[task["id"]]["seconds"] = 2.0
            s.select({"task": task["id"]})
            s.want["keep"] = True
            s.task = None
            s._enter(s.world, s.robot, {**task, "seconds": 2.0})
            run = s.run_task
            ticks = 0
            while run.phase != "done" and ticks < 2000:
                s.receive({"head": [0, 1.5, 0, 0, 0, 0, 1], "left": None, "right": None})
                s.want = {}
                s.tick()
                ticks += 1
                if run.phase in ("waiting", "countdown"):
                    time.sleep(0.01)
            assert run.result and run.result["reason"] == "time", run.result
            folder = Path(run.result["folder"])
            meta = json.loads((folder / "meta.json").read_text())
            assert meta["world"] == world_id and meta["robot"] == "g1" and meta["seconds"] > 1.5, (meta["world"], meta["seconds"])
            problems = R.validate(folder)
            assert not problems, (world_id, problems)
    print(f"package recordings ok ({len(ids[:2])} worlds)")


if __name__ == "__main__":
    test_private_means_private()
    test_gate_at_the_door()
    test_packed_hands()
    test_baked_visual()
    test_menu_and_switching()
    test_package_task()
    test_package_recording()
    test_r1()
    test_attempt_through_the_session()
    print("ok")
