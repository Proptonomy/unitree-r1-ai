"""The numpy reference runs again, from the bundle's own robots as they are, without re-exporting anything: for when something the app applies at
runtime (robot.json's foot_timeconst) has changed what Swift has to match. Writes only ~/.cache/r1ai/avp_native/parity/robot_<id>.

    R1AI_G1_POLICY=groot sim/household/.venv/bin/python avp/native/tools/parity_refresh.py [r1 t1 h1 h1_2]
"""

import json
import sys
import tempfile
from pathlib import Path

import mujoco

import robots as R

for robot in sys.argv[1:] or ["r1", "t1", "h1", "h1_2"]:
    folder = R.OUT / robot
    definition = json.loads((folder / "robot.json").read_text())
    physics = mujoco.MjModel.from_binary_path(str(folder / "bare.mjb"))
    R.apply_foot_timeconst(physics, definition.get("foot_timeconst"))
    out = R.PARITY / f"robot_{robot}"
    if robot == "r1":
        R.run_r1_reference(physics, out)
    elif robot == "t1":
        R.run_t1_reference(physics, definition, R.RG.read_tensors(R.G1M.CACHE / "booster_gym/deploy/models/T1.pt"), out)
    elif robot in ("h1", "h1_2"):
        R.run_h1_reference(physics, definition, R.h1_policy(Path(tempfile.mkdtemp()), robot), out)
    else:
        print(f"{robot}: no reference here")
