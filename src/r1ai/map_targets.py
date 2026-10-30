"""Resolve a selected map object and provide a fresh, advisory pilot hint.

Object identities are resolved against server data; the browser never supplies a
movement command or a trusted position. Navigation remains camera-led and bounded
by PilotRunner and the bridge's existing limits.
"""

import math
from typing import Any, Dict


def target_hint(ref: Dict[str, Any], backend, memory) -> Dict[str, Any]:
    for key in ("source", "kind", "key", "map_id", "label"):
        if not isinstance(ref.get(key), str) or not ref[key] or len(ref[key]) > 200:
            raise ValueError("select a map object again (invalid %s)" % key)
    source, kind, key = ref["source"], ref["kind"], ref["key"]
    if source == "memory":
        snap = memory.snapshot()
        if ref["map_id"] != snap["map_id"] or kind != "landmark":
            raise ValueError("the memory map changed; select the object again")
        obj = next((p for p in snap["landmarks"] if str(p["id"]) == key), None)
        if obj is None:
            raise ValueError("that landmark is no longer in memory")
        label, x, y = obj["label"], obj["x"], obj["y"]
        pose = snap["pose"]
        px, py, heading = pose["x"], pose["y"], pose["yaw_deg"]
    elif source == "sim":
        if backend.name != "sim" or not hasattr(backend, "world"):
            raise ValueError("simulator targets require the simulator; select a current map object")
        world = backend.world()
        if ref["map_id"] != str(world.get("name") or "sim"):
            raise ValueError("the simulator scene changed; select the object again")
        groups = {"box": "boxes", "pillar": "pillars", "person": "people", "animal": "animals"}
        if kind == "door" and key == "door":
            obj = world.get("door")
            if not obj:
                raise ValueError("that door is no longer on the map")
            a, b = obj.get("a", [obj.get("x"), obj.get("y0")]), obj.get("b", [obj.get("x"), obj.get("y1")])
            x, y = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
            label = obj.get("name") or "Door"
        elif kind in groups:
            items = world.get(groups[kind], [])
            if kind in ("person", "animal"):
                obj = next((p for p in items if str(p.get("id")) == key), None)
            else:
                obj = next((p for i, p in enumerate(items) if str(i) == key), None)
            if obj is None:
                raise ValueError("that object is no longer on the map")
            x, y = obj["pos"][:2]
            label = ("Person " + str(obj["id"])) if kind == "person" else (
                str(obj.get("kind") or "Animal").capitalize() + " " + str(obj["id"]) if kind == "animal"
                else obj.get("name") or kind.capitalize())
        else:
            raise ValueError("select a supported map object")
        pose = backend.state().get("pose") or {}
        px, py, heading = pose.get("x"), pose.get("y"), pose.get("heading_deg")
    else:
        raise ValueError("map target source must be memory or sim")
    if label != ref["label"]:
        raise ValueError("the selected object changed; select it again")
    if any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in (x, y, px, py, heading)):
        raise ValueError("the map has no valid position for this target or robot")
    dx, dy = x - px, y - py
    bearing = (math.degrees(math.atan2(dy, dx)) - heading + 180) % 360 - 180
    distance = math.hypot(dx, dy)
    hint = (
        'Selected %s map object %r at map coordinates (%.2f, %.2f). '
        'Expected direction from the robot NOW: %+.1f degrees (left positive), about %.2f m away. '
        'Use this to distinguish it from similar objects and to search in the correct direction. '
        'Map positions are hints, not proof of a clear route or arrival. Verify the target and '
        'obstacles in the current camera image; stay a safe distance from people and objects.'
    ) % (source, label, x, y, bearing, distance)
    return {"label": label, "x": float(x), "y": float(y), "bearing_deg": bearing, "distance_m": distance, "hint": hint}
