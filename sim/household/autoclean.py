"""Task: clean the apartment on the robot's own sensors. From the hall the robot finds its way to the bedroom on its
head lidar + camera map (autonav.py's Navigator: occupancy grid, A*, replanning), strips the bed (strip_bed.strip),
finds its way to the kitchen and wipes the worktop with the sponge (wipe_counter.wipe), and walks back to where it
started. Rooms are given as goal points, like "go to the kitchen"; walls, doors and furniture are not: the paths
come from the map it builds while it walks.

    .venv/bin/python autoclean.py [--robot r1]

Measured: the bed job (sheet left on the mattress), the kitchen job (share of the worktop wiped, crumbs), whether it
got to each room and back, collisions with furniture and walls on the way (autonav's Monitor), falls.
"""

from __future__ import annotations

import json

import numpy as np

import apartment as A
import autonav as AN
import strip_bed
import wipe_counter
from sim import Fell, Sim, cli

PARAMS = {k: v for k, v in AN.PARAMS.items() if k != "order"}


def run(opts: dict, summary: str | None) -> dict:
    lay = opts.get("layout", A.L)
    opts = {k: v for k, v in opts.items() if k not in ("rooms", "skip_routes")}     # the whole apartment, on foot
    sim = Sim(**{**opts, "start": lay.start}, cloths=("sheet",), tools=("sponge",))
    sim.tint("sheet", (0.62, 0.62, 0.64, 1.0))          # the old sheet: grey
    result = {"task": "autoclean", "robot": sim.robot, "params": {k: AN.P(sim, k) for k in PARAMS}}
    nav = AN.Navigator(sim)
    mon = AN.Monitor(sim, nav.sens)
    sim.on_tick.append(mon)
    start = sim.r.base_pos(sim.d)[:2].copy()
    reached = {}
    nxt = {"sensor": 0.0, "map": 0.0, "on": True}

    def watch(s):
        if nxt["on"] and s.t >= nxt["sensor"]:       # camera + map to the browser while it navigates
            nxt["sensor"] = s.t + 1.0
            with_map = s.t >= nxt["map"]
            if with_map:
                nxt["map"] = s.t + 5.0
            nav.emit_sensor(with_map)

    sim.on_tick.append(watch)

    def go(name, goal):
        nxt["on"] = True
        sim.caption = f"find the way to the {name} (lidar + camera map)"
        sim.event("goal", room=name, xy=[round(goal[0], 2), round(goal[1], 2)])
        ok = nav.go(goal, name)
        reached[name] = ok
        sim.event("reached" if ok else "gave up", room=name)
        nxt["on"] = False                            # (no sensor stream while the hands work: cheaper)
        return ok

    try:
        sim.hold(1.0)
        result["sheet_on_bed_start"] = sim.cloth_on_bed()
        result["crumbs_start"] = wipe_counter.crumbs(sim)
        nav.sense(force=True)
        if go("bedroom", AN.GOALS["bedroom"]):
            try:
                strip_bed.strip(sim, result)
            except RuntimeError as e:                # nothing within reach to pinch
                result["bed_error"] = str(e)
            for s in ("left", "right"):              # nothing in hand while it walks on
                sim.release(s)
            sim.arms_home()
        if go("kitchen", AN.GOALS["kitchen"]):
            wipe_counter.wipe(sim, result)
        go("start", tuple(start))
        result["fell"] = False
    except Fell as e:
        result["fell"] = True
        result["error"] = str(e)
    here = sim.r.base_pos(sim.d)[:2]
    result["sheet_on_bed_end"] = sim.cloth_on_bed()
    result["sheet_in_basket"] = sim.cloth_in_basket()
    result["crumbs_end"] = wipe_counter.crumbs(sim)
    result.setdefault("counter_wiped_share", 0.0)
    result["rooms_reached"] = [k for k, v in reached.items() if v]
    result["returned"] = bool(reached.get("start")) and float(np.linalg.norm(here - start)) < 0.5
    result["collisions"] = len(mon.episodes)
    result["collision_list"] = mon.episodes[:20]
    result["walked_m"] = round(mon.walked, 1)
    result["lidar_scans"] = nav.sens.scans
    result["camera_frames"] = nav.sens.frames
    nav.sens.close()
    out = sim.close(summary, **result)
    if not opts.get("emit"):
        print(json.dumps({k: v for k, v in out.items() if k != "events"}, indent=1))
    return out


if __name__ == "__main__":
    cli(run, __doc__, "autoclean")
