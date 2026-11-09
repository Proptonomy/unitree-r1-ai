"""The parts of the world tools that don't need a real plan: a small DXF made here, parsed and built into a shell. Nothing from a real building.

    sim/household/.venv/bin/python avp/worlds/tests/test_worlds.py
"""

from __future__ import annotations

import json
import math
import struct
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import deps  # noqa: E402

deps.ready()

import ezdxf  # noqa: E402
import numpy as np  # noqa: E402

import furnish as F  # noqa: E402
import mesh as M  # noqa: E402
import pieces as P  # noqa: E402
import plan_dxf  # noqa: E402
import shell as S  # noqa: E402


def rect(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def lines(msp, layer, pts):
    for a, b in zip(pts, pts[1:] + pts[:1]):
        msp.add_lwpolyline([a, b], dxfattribs={"layer": layer})


def small_flat(path: Path):
    """Two rooms, 6 x 4 m outside: a wall between them with a door in it, a window, a table in one and a far-off appliance that shares a stray end point with the next icon."""
    doc = ezdxf.new(setup=False)
    doc.header["$INSUNITS"] = 6
    msp = doc.modelspace()

    def wall(p):
        h = msp.add_hatch(dxfattribs={"layer": "Poly-WallsHatch"})
        h.paths.add_polyline_path(p)

    for p in (rect(0, 0, 6, 0.1), rect(0, 3.9, 6, 4), rect(0, 0, 0.1, 4), rect(5.9, 0, 6, 4), rect(3, 0, 3.1, 4)):
        wall(p)
    for layer, p in (("Poly-Doors", rect(3, 1.5, 3.1, 2.3)), ("Poly-Windows", rect(1, 0, 2, 0.1))):
        h = msp.add_hatch(dxfattribs={"layer": layer})
        h.paths.add_polyline_path(p)
    for name, p in (("Kitchen", rect(0.05, 0.05, 3.05, 3.95)), ("Bedroom", rect(3.05, 0.05, 5.95, 3.95))):
        msp.add_lwpolyline(p + [p[0]], dxfattribs={"layer": "Poly-Rooms"})
        cx, cy = np.mean(p, axis=0)
        msp.add_mtext(f"\\A1;{name}", dxfattribs={"layer": "Poly-RoomLabels", "insert": (cx, cy)})
    lines(msp, "Poly-Furniture", rect(0.8, 1.5, 2.0, 2.5))
    # a washer template in one room and a stray line in another, in one file run: they must come apart
    washer = rect(5.0, 0.2, 5.65, 0.8)
    for k in range(26):
        a = washer[k % 4]
        b = washer[(k + 1) % 4]
        msp.add_lwpolyline([a, b], dxfattribs={"layer": "Poly-Appliances"})
    far = (0.5, 3.5)
    msp.add_lwpolyline([washer[0], far], dxfattribs={"layer": "Poly-Appliances"})
    doc.saveas(path)
    csv_path = path.with_suffix(".csv")
    csv_path.write_text("Room,Description,Value\nKitchen,Floor area [m^2],11.1\nKitchen,Volume [m^3],27.75\nBedroom,Floor area [m^2],10.7\nBedroom,Volume [m^3],26.75\n")
    return csv_path


def test_parse_and_shell():
    with tempfile.TemporaryDirectory() as d:
        dxf = Path(d) / "plan.dxf"
        csv_path = small_flat(dxf)
        plan = plan_dxf.parse(dxf, csv_path)
    assert len(plan["rooms"]) == 2
    kitchen = next(r for r in plan["rooms"] if r["label"] == "Kitchen")
    assert abs(kitchen["height"] - 2.5) < 0.01, "height is volume over area"
    kinds = sorted(o["kind"] for o in plan["openings"])
    assert kinds == ["door", "window"]
    assert any(o["type"] == "table" for o in plan["objects"])
    shell = S.Shell(plan, {"door_h": 2.0})
    assert abs(shell.height - 2.5) < 0.01
    built = {r.label: r.interior.area for r in shell.rooms}
    for name, area in (("Kitchen", 11.1), ("Bedroom", 10.7)):
        assert abs(built[name] - area) / area < 0.08, f"{name}: built {built[name]:.2f} against {area}"
    door = next(o for o in shell.openings if o.kind == "door")
    assert not door.exterior, "a door between two rooms isn't an exterior door"
    window = next(o for o in shell.openings if o.kind == "window")
    assert window.exterior
    # the door is really open at floor level and closed above it
    from shapely.geometry import Point
    assert not shell.solid_cut.contains(Point(*door.centre)), "the door's rectangle cuts the wall"
    boxes = shell.wall_colliders()
    assert any(b.name.startswith("lintel") for b in boxes), "a lintel over the door"
    assert any(b.name.startswith("sill") for b in boxes), "a sill under the window"


def test_roof_is_found_from_room_heights():
    """Rooms under a known gable, each given its mean height: the fit finds the ridge and says the fit is good. A flat ceiling isn't fitted."""
    truth = S.Roof(axis=1, ridge=2.5, half_flat=0.5, tan=math.tan(math.radians(40)), top=2.4, rms=0.0)
    rooms = []
    for x0, x1, y0, y1 in ((0, 3, 0, 1.5), (3, 6, 0, 1.5), (0, 6, 1.5, 3.5), (0, 3, 3.5, 5), (3, 6, 3.5, 5)):
        X, Y = np.meshgrid(np.arange(x0 + 0.05, x1, 0.1), np.arange(y0 + 0.05, y1, 0.1))
        rooms.append({"label": "r", "polygon": rect(x0, y0, x1, y1), "height": float(truth.at(X, Y).mean()), "area": (x1 - x0) * (y1 - y0)})
    roof, plain = S.fit_roof(rooms)
    assert roof.axis == 1 and abs(roof.ridge - 2.5) <= 0.3 and roof.rms < 0.05 < plain, (roof, plain)
    assert abs(float(truth.at(1.0, 2.5)) - 2.4) < 1e-9
    assert abs(float(truth.at(1.0, 2.5 + 0.5 + 1.0)) - (2.4 - truth.tan)) < 1e-9, "falls beyond the flat part"
    assert float(truth.at(1.0, 50.0)) == S.KNEE, "and stops at the knee wall"


def test_rounded_box_normals_and_winding():
    v, n, f = M.rounded_box((0.5, 0.3, 0.2), 0.05, 2)
    assert (np.abs(v) <= np.array([0.5, 0.3, 0.2]) + 1e-9).all()
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    centre = v[f].mean(axis=1)
    assert ((fn * centre).sum(axis=1) > -1e-9).mean() > 0.99, "triangles face out"


def test_extrude_faces_out():
    from shapely.geometry import Polygon

    p = Polygon(rect(0, 0, 2, 1), [rect(0.5, 0.25, 1.5, 0.75)])
    v, n, f = M.extrude(p, 0.0, 2.0)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    assert (fn * n[f[:, 0]]).sum(axis=1).min() > 0.99, "winding agrees with the normals"
    hole_inner = (v[:, 0] > 0.4) & (v[:, 0] < 1.6) & (v[:, 1] > 0.2) & (v[:, 1] < 0.8) & (np.abs(n[:, 2]) < 0.5)
    assert hole_inner.any()
    middle = v[hole_inner].mean(axis=0)[:2]
    assert (n[hole_inner][:, :2] * (middle - v[hole_inner][:, :2])).sum(axis=1).min() >= -1e-6, "a hole's walls face into the hole"


def test_visual_writes_the_apps_format():
    vis = M.Visual()
    b = vis.material("wall", "wall", [1, 1, 1, 1], 0.9)
    b.add(M.box((1, 1, 1)))
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "v.g1h"
        hdr = vis.write(out, {"note": "", "wallHeight": 2.4, "rooms": [], "places": [], "lamps": [], "walls": [], "blockers": [], "raised": [], "footprint": [0, 1, 0, 1], "start": ""})
        raw = out.read_bytes()
    assert raw[:4] == b"G1HS"
    version, size = struct.unpack("<II", raw[4:12])
    assert version == 1
    head = json.loads(raw[12:12 + size])
    g = head["groups"][0]
    assert len(raw) == 12 + size + g["vertices"] * 24 + g["triangles"] * 12
    assert head["triangles"] == hdr["triangles"] == 12


def test_box_collider_shape_is_where_it_says():
    f = P.Frame(1.0, 2.0, math.pi / 2)
    assert np.allclose(f.point((1, 0, 0)), (1, 3, 0))


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
