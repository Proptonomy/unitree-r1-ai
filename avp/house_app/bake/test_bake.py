"""The bake's light, tested by what can't be argued with. Runs the real tool on small worlds written here, on the Mac's GPU.

    sim/household/.venv/bin/python avp/house_app/bake/test_bake.py

A sealed room with no lamps and no window is black: any light in it is a leak. Open a window and the floor under it is brighter than the far corner. A box on the floor is darker beside it than away from it.
"""

from __future__ import annotations

import io
import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

BAKE = Path.home() / ".cache/g1house-swiftpm/house-bake"


def box(lo, hi, inward=False):
    lo, hi = np.array(lo, float), np.array(hi, float)
    c = np.array([[lo[0], lo[1], lo[2]], [hi[0], lo[1], lo[2]], [hi[0], hi[1], lo[2]], [lo[0], hi[1], lo[2]],
                  [lo[0], lo[1], hi[2]], [hi[0], lo[1], hi[2]], [hi[0], hi[1], hi[2]], [lo[0], hi[1], hi[2]]])
    faces = [([0, 3, 2, 1], (0, 0, -1)), ([4, 5, 6, 7], (0, 0, 1)), ([0, 1, 5, 4], (0, -1, 0)), ([1, 2, 6, 5], (1, 0, 0)), ([2, 3, 7, 6], (0, 1, 0)), ([3, 0, 4, 7], (-1, 0, 0))]
    v, n, f = [], [], []
    for ids, normal in faces:
        k = len(v)
        v += [c[i] for i in ids]
        n += [normal] * 4
        f += [[k, k + 1, k + 2], [k, k + 2, k + 3]]
    return np.array(v), np.array(n, float), np.array(f)


def write(path: Path, parts: list, lamps=()):
    groups, blob = [], b""
    for name, kind, rgba, boxes in parts:
        v, n, f = [], [], []
        k = 0
        for lo, hi in boxes:
            bv, bn, bf = box(lo, hi)
            v.append(bv); n.append(bn); f.append(bf + k)
            k += len(bv)
        v, n, f = np.concatenate(v).astype("<f4"), np.concatenate(n).astype("<f4"), np.concatenate(f).astype("<u4")
        groups.append({"name": name, "kind": kind, "rgba": rgba, "roughness": 0.9, "metallic": 0, "vertices": len(v), "triangles": len(f), "lo": v.min(0).tolist(), "hi": v.max(0).tolist()})
        blob += v.tobytes() + n.tobytes() + f.tobytes()
    header = {"version": 1, "groups": groups, "triangles": sum(g["triangles"] for g in groups), "robotTriangles": 0, "wallHeight": 2.5, "rooms": [], "places": [], "lamps": list(lamps), "walls": [], "blockers": [], "raised": [],
              "footprint": [0, 4, 0, 4], "start": "", "sun": {"azimuth_deg": 270, "elevation_deg": 40}}
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 4)
    path.write_bytes(b"G1HS" + struct.pack("<II", 1, len(text)) + text + blob)


def bake(raw: Path, out: Path, *extra) -> dict:
    subprocess.run([str(BAKE), str(raw), str(out), "--spp", "1024", *extra], check=True, capture_output=True)
    data = out.read_bytes()
    n = struct.unpack("<I", data[8:12])[0]
    h = json.loads(data[12:12 + n])
    at = 12 + n
    for g in h["groups"]:
        at += g["vertices"] * (32 if g.get("uv") else 24) + g["triangles"] * 12
    h["_images"] = {}
    for t in h["textures"]:
        h["_images"][t["name"]] = imageio.imread(io.BytesIO(data[at:at + t["bytes"]]))
        at += t["bytes"]
    h["_raw"] = data
    return h


def floor_map(h: dict):
    """Where a point on the floor (x, z) is in its atlas: an affine fit to the floor group's top vertices."""
    data = h["_raw"]
    at = 12 + struct.unpack("<I", data[8:12])[0]
    for g in h["groups"]:
        nv = g["vertices"]
        size = nv * (32 if g.get("uv") else 24) + g["triangles"] * 12
        if g["kind"] == "floor":
            p = np.frombuffer(data, "<f4", nv * 3, at).reshape(-1, 3)
            uv = np.frombuffer(data, "<f4", nv * 2, at + nv * 24).reshape(-1, 2)
            normals = np.frombuffer(data, "<f4", nv * 3, at + nv * 12).reshape(-1, 3)
            top = (np.abs(p[:, 1]) < 1e-3) & (normals[:, 1] > 0.9)     # the top face only: its sides' upper corners are at the same height, elsewhere in the atlas
            A = np.column_stack([p[top, 0], p[top, 2], np.ones(top.sum())])
            coef, *_ = np.linalg.lstsq(A, uv[top], rcond=None)
            image = h["_images"]["atlas-wood-floor"][:, :, :3].astype(float).mean(axis=2)
            H, W = image.shape

            def read(x, z):
                u, v = np.array([x, z, 1.0]) @ coef
                j, i = int(u * W), int(v * H)
                return image[max(i - 3, 0):i + 4, max(j - 3, 0):j + 4].mean()
            return read
        at += size
    raise SystemExit("no floor group")


def room(window: bool):
    W, D, H, T = 4.0, 4.0, 2.5, 0.1
    # in RealityKit's axes: x, y up, z. Walls round 0-4, a floor and a ceiling. A window: a hole in the south wall (z = 4) 1.5-2.5 across, 1-2 high
    walls = [((-T, 0, -T), (W + T, H, 0)), ((-T, 0, 0), (0, H, D)), ((W, 0, 0), (W + T, H, D))]
    if window:
        walls += [((-T, 0, D), (1.5, H, D + T)), ((2.5, 0, D), (W + T, H, D + T)), ((1.5, 0, D), (2.5, 1, D + T)), ((1.5, 2, D), (2.5, H, D + T))]
    else:
        walls += [((-T, 0, D), (W + T, H, D + T))]
    return [("walls", "wall", [0.9, 0.9, 0.9, 1], walls),
            ("floor", "floor", [0.6, 0.6, 0.6, 1], [((-T, -T, -T), (W + T, 0, D + T))]),
            ("ceiling", "ceiling", [0.9, 0.9, 0.9, 1], [((-T, H, -T), (W + T, H + T, D + T))])]


def main():
    assert BAKE.exists(), f"{BAKE}: run avp/house_app/bake/build.sh"
    failed = 0

    def expect(ok, what):
        nonlocal failed
        print(("PASS  " if ok else "FAIL  ") + what)
        failed += 0 if ok else 1

    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        write(t / "sealed.g1h", room(False))
        h = bake(t / "sealed.g1h", t / "sealed_out.g1h", "--exposure", "2")
        # Inside it, right up to the walls: the box's outsides are in sunlight, as they should be
        read = floor_map(h)
        inside = [read(x, z) for x in np.linspace(0.05, 3.95, 12) for z in np.linspace(0.05, 3.95, 12)]
        expect(max(inside) <= 3, f"a sealed room with no lamp is black, up to its walls: brightest pixel {max(inside):.1f} of 255: anything more is a leak")

        write(t / "lamp.g1h", room(False), lamps=[{"room": "a", "x": 2, "y": -2}])
        h = bake(t / "lamp.g1h", t / "lamp_out.g1h", "--exposure", "1")
        expect(h["_images"]["atlas-paint"][:, :, :3].max() > 40, "a lamp lights it")

        write(t / "window.g1h", room(True))
        h = bake(t / "window.g1h", t / "window_out.g1h", "--exposure", "1")
        floor = h["_images"]["atlas-wood-floor"][:, :, :3].astype(float)
        # the floor's one chart fills its atlas, near enough. Mean brightness by quarter along the side the window's on.
        luma = floor.mean(axis=2)
        rows = np.array_split(np.arange(luma.shape[0]), 6)
        cols = np.array_split(np.arange(luma.shape[1]), 6)
        means = np.array([[luma[np.ix_(r, c)].mean() for c in cols] for r in rows])
        expect(means.max() > means.min() * 2.5, f"with a window, the floor isn't flat: {means.min():.0f} to {means.max():.0f}")
        expect(means.max() > 20, "and daylight gets in")

        # a box standing on the floor: darker against it than further off
        parts = room(True) + [("block", "static", [0.5, 0.5, 0.5, 1], [((1.4, 0, 1.4), (2.6, 0.6, 2.6))])]
        write(t / "box.g1h", parts)
        h2 = bake(t / "box.g1h", t / "box_out.g1h", "--exposure", "1")
        read = floor_map(h2)
        # the box covers 1.4-2.6 on both axes. Against each of its sides, and 70 cm further off: the side away from the window's sun counts, north here
        near = [read(1.35, 2.0), read(2.65, 2.0), read(2.0, 1.35)]
        far = [read(0.7, 2.0), read(3.3, 2.0), read(2.0, 0.7)]
        darker = sum(n < f * 0.92 for n, f in zip(near, far))
        expect(darker >= 2, f"against a box the floor is darker than further off: {np.round(near)} against {np.round(far)}")
        # the same floor without the box says the box did that
        read_open = floor_map(h)
        expect(read(1.35, 2.0) < read_open(1.35, 2.0), "and it's the box that did it")
    print("ALL PASSED" if not failed else f"{failed} FAILED")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
