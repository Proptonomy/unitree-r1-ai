"""Unitree H2 with SharpaWave five-finger hands: one URDF, made by grafting the hands onto the H2's wrists.

    python h2_sharpa.py [--cache DIR]          writes DIR/isaac/h2_sharpa/h2_sharpa.urdf and prints a check

Sources (fetched into the cache, nothing committed): Unitree's H2 (unitree_ros `robots/h2_description/H2.urdf`,
BSD-3) and Sharpa's Wave hands (sharpa-urdf-usd-xml `wave_01/{left,right}_sharpa_wave/*_with_flange.urdf`,
Apache-2.0). Fetch them with `fetch()` (git sparse checkout) or sim/household/fetch.sh.

The graft, as dex5.py does for the Dex5 on the G1 and R1: the H2's own hand link (`<side>_hand_link`, a 0.42 kg
placeholder hand fixed 5.8 cm out from `<side>_wrist_yaw_link`) goes, and the Wave's flange is fixed where it was.
Frames: in the H2's wrist_yaw_link frame the forearm points along +x and the palm (arms hanging) faces the body: -y on
the left, +y on the right; the index side is +z. In the Wave URDF the fingers point along +z, the palm faces +x
(fingers flex toward +x: index MCP_FE turns about +y) and the thumb sits on -y (left) / +y (right). So Wave +z -> +x,
Wave +x (palm) -> -y (left) / +y (right), and the thumb ends up on +z (the hand held as for a handshake).

Only the Python standard library and numpy: the same file runs on the Mac and in the Isaac Sim venv on the PC.
"""

from __future__ import annotations

import os
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

CACHE = Path(os.environ.get("R1AI_HOUSEHOLD_CACHE", Path.home() / ".cache/r1ai/household"))
H2_DIR = "unitree_ros/robots/h2_description"
WAVE_DIR = "sharpa-urdf-usd-xml/wave_01"
# Wave frame -> H2 wrist_yaw_link frame (columns: where the Wave's x, y, z go)
ROT = {"left": np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]),
       "right": np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])}


def fetch(cache: Path = CACHE):
    """Sparse checkouts of the two repositories into the cache (idempotent)."""
    ur = cache / "unitree_ros"
    if not (cache / H2_DIR).exists():
        # a checkout of its own, moved in: the PC's unitree_ros is a copied folder, not a git checkout
        tmp = cache / "unitree_ros-h2"
        if not tmp.exists():
            subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
                            "https://github.com/unitreerobotics/unitree_ros.git", str(tmp)], check=True)
        subprocess.run(["git", "-C", str(tmp), "sparse-checkout", "set", "robots/h2_description"], check=True)
        (ur / "robots").mkdir(parents=True, exist_ok=True)
        (tmp / H2_DIR.split("/", 1)[1]).rename(cache / H2_DIR)
    sw = cache / "sharpa-urdf-usd-xml"
    if not sw.exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/sharpa-robotics/sharpa-urdf-usd-xml.git",
                        str(sw)], check=True)


def rpy_of(R: np.ndarray) -> tuple[float, float, float]:
    """URDF roll-pitch-yaw (R = Rz(yaw) Ry(pitch) Rx(roll)) of a rotation matrix."""
    pitch = float(np.arcsin(-np.clip(R[2, 0], -1, 1)))
    if abs(np.cos(pitch)) > 1e-6:
        roll = float(np.arctan2(R[2, 1], R[2, 2]))
        yaw = float(np.arctan2(R[1, 0], R[0, 0]))
    else:                                   # gimbal lock: put it all in yaw
        roll, yaw = 0.0, float(np.arctan2(-R[0, 1], R[1, 1]))
    return roll, pitch, yaw


def build(cache: Path = CACHE, out: Path | None = None) -> Path:
    h2 = cache / H2_DIR
    root = ET.parse(h2 / "H2.urdf").getroot()
    root.set("name", "h2_sharpa")
    for el in root.iter("mesh"):             # absolute mesh paths: the importers resolve them without a package
        el.set("filename", str((h2 / el.get("filename")).resolve()).replace("\\", "/"))
    for side in ("left", "right"):
        joint = next(j for j in root.findall("joint") if j.get("name") == f"{side}_hand_joint")
        xyz = joint.find("origin").get("xyz")
        root.remove(joint)
        root.remove(next(link for link in root.findall("link") if link.get("name") == f"{side}_hand_link"))
        wd = cache / WAVE_DIR / f"{side}_sharpa_wave"
        hand = ET.parse(wd / f"{side}_sharpa_wave_with_flange.urdf").getroot()
        for el in hand.iter("mesh"):
            f = el.get("filename").replace(f"package://{side}_sharpa_wave/", "")
            el.set("filename", str((wd / f).resolve()).replace("\\", "/"))
        for el in hand.iter("material"):     # unnamed materials clash once two hands share a file
            if not el.get("name"):
                el.set("name", f"{side}_wave")
        for el in list(hand):
            if el.tag in ("link", "joint"):
                root.append(el)
        mount = ET.SubElement(root, "joint", name=f"{side}_wave_mount", type="fixed")
        ET.SubElement(mount, "origin", xyz=xyz, rpy=" ".join(f"{v:.6f}" for v in rpy_of(ROT[side])))
        ET.SubElement(mount, "parent", link=f"{side}_wrist_yaw_link")
        ET.SubElement(mount, "child", link=f"{side}_hand_flange")
    out = out or cache / "isaac" / "h2_sharpa" / "h2_sharpa.urdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(out, encoding="utf-8", xml_declaration=True)
    return out


def check(path: Path) -> dict:
    root = ET.parse(path).getroot()
    joints = root.findall("joint")
    movable = [j.get("name") for j in joints if j.get("type") != "fixed"]
    mass = sum(float(link.find("inertial/mass").get("value")) for link in root.findall("link")
               if link.find("inertial/mass") is not None)
    return {"links": len(root.findall("link")), "joints": len(joints), "movable": len(movable),
            "hand_joints": sum("sharpa" not in n and ("thumb" in n or "index" in n or "middle" in n or "ring" in n
                                                      or "pinky" in n) for n in movable),
            "mass_kg": round(mass, 2)}


if __name__ == "__main__":
    import argparse
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=CACHE)
    ap.add_argument("--fetch", action="store_true")
    a = ap.parse_args()
    if a.fetch:
        fetch(a.cache)
    p = build(a.cache)
    print(p)
    print(json.dumps(check(p)))
