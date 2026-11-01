"""The physics sim (sim/mujoco-web) is driven with our names and numbers: check its copies against ours.

Its Follow mode (src/r1ai/follow.ts, armsdk.ts) maps our arm-SDK joints onto Unitree's R1 AIR MJCF and turns bridge
walks into remote sticks with the Wi-Fi backend's rule. These are TypeScript copies, so a change on our side must show
up there: the joint ranges (same signs and zeros), the arm-SDK gains and the stick constants are compared here.
"""

import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from r1ai.backends import webrtc
from r1ai.joints import ARM_SDK_JOINTS, ARM_SDK_KD, ARM_SDK_KP, LIMITS

SIM = Path(__file__).resolve().parent.parent / "sim" / "mujoco-web"


def _ts_list(src: str, name: str) -> list:
    m = re.search(r"%s\s*=\s*\[([^\]]*)\]" % name, src)
    assert m, name
    return [x.strip().strip('"') for x in m.group(1).split(",") if x.strip()]


def test_air_arm_joints_match_the_mjcf_and_our_limits():
    src = (SIM / "src/r1ai/armsdk.ts").read_text()
    ours = _ts_list(src, "AIR_ARM_JOINTS")
    assert len(ours) == 8 and set(ours) <= set(ARM_SDK_JOINTS)
    joints = {j.get("name"): j for j in ET.parse(SIM / "public/assets/models/r1/r1_air.xml").iter("joint")}
    air = _ts_list((SIM / "src/robots/r1_air.ts").read_text(), "JOINT_NAMES")
    for n in ours:
        sim = n + "_joint"
        assert sim in joints and sim in air, sim
        lo, hi = (float(v) for v in joints[sim].get("range").split())
        assert math.isclose(lo, LIMITS[n][0], abs_tol=1e-4) and math.isclose(hi, LIMITS[n][1], abs_tol=1e-4), (n, lo, hi)
    # the AIR has no wrist roll, waist or head motors: those arm-SDK slots must not be mapped
    for n in set(ARM_SDK_JOINTS) - set(ours):
        assert n + "_joint" not in air


def test_arm_sdk_gains_are_ours():
    src = (SIM / "src/r1ai/armsdk.ts").read_text()
    ours = _ts_list(src, "AIR_ARM_JOINTS")
    kp = [float(v) for v in _ts_list(src, "const KP")]
    kd = [float(v) for v in _ts_list(src, "const KD")]
    assert kp == [ARM_SDK_KP[n] for n in ours]
    assert kd == [ARM_SDK_KD[n] for n in ours]


def test_stick_rule_matches_the_wifi_backend():
    src = (SIM / "src/r1ai/follow.ts").read_text()
    for name in ("VX_FULL", "VY_FULL", "WZ_FULL", "MIN_FWD_STICK", "STICK_LEAD_S"):
        m = re.search(r"\b%s = ([0-9.]+)" % name, src)
        assert m and float(m.group(1)) == getattr(webrtc, name), name
