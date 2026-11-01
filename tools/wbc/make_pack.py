"""Write a trained policy as a policy pack for the physics sim (sim/mujoco-web), next to Unitree's packs.

    .venv/bin/python make_pack.py policies/r1wbc_v1.onnx
    # -> ~/.cache/r1ai/policy-packs/r1ai/r1wbc_v1/{pack.json, config.yaml, checkpoints/r1wbc_v1.onnx}

The sim imports the folder on its next load (the folder listing changes) and runs it with our driver,
sim/mujoco-web/src/r1ai/wbc.ts, which builds the same 68-value observation as wbc_common.policy_obs. Every
constant the driver needs (standing pose, action scale, soft limits, gains, command ranges) is written here from
wbc_common, so the TypeScript side copies nothing by hand. The folder is generated, not committed: the ONNX lives
in policies/.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import yaml

import r1_model
import wbc_common as C

PACKS = Path(os.environ.get("R1AI_POLICY_PACKS", Path.home() / ".cache/r1ai/policy-packs"))


def _r(a, nd=4):
    return [round(float(x), nd) for x in np.asarray(a).ravel()]


def pack_config(name: str, onnx_file: str, gait_freq: float, cmd_delay: float = 0.0, noise: dict | None = None) -> dict:
    gains = [r1_model.GAINS[n.split("_", 1)[1]] for n in C.JOINTS]
    return {
        "name": name,
        "robot": "r1_air",
        "family": "r1ai_wbc",
        "source": "tools/wbc (r1ai): our leg policy, trained in MuJoCo Playground",
        "control": {"step_dt": C.CTRL_DT, "sim_dt": C.SIM_DT, **({"cmd_delay": cmd_delay} if cmd_delay else {})},
        "policy": {"path": onnx_file, "num_act": C.N_LEG},
        "r1": {"models": ["air"]},
        "r1wbc": {
            "joint_names": [n + "_joint" for n in C.JOINTS],
            "obs_size": C.OBS_SIZE,
            "stand_q": _r(C.STAND_Q),
            "action_scale": _r(C.ACTION_SCALE),
            "leg_soft_lo": _r(C.LEG_SOFT_LO),
            "leg_soft_hi": _r(C.LEG_SOFT_HI),
            "kp": [g[0] for g in gains],
            "kd": [g[1] for g in gains],
            "gait_freq": gait_freq,
            "stand_eps": C.STAND_EPS,
            "vel_range": [C.VX[0], C.VX[1], C.VY[0], C.VY[1], C.WZ[0], C.WZ[1]],
            "height_range": list(C.HEIGHT),
            "lean_range": list(C.PITCH),
            "stand_height": C.STAND_HEIGHT,
            "walk_height_min": C.WALK_HEIGHT_MIN,
            "walk_lean_max": C.WALK_PITCH_MAX,
            **({"noise": noise} if noise else {}),
        },
        "control_ui": {
            "actions": [
                {"group": "Body (height, lean)", "items": [
                    {"combo": "L1+Up", "label": "Raise 5 cm"},
                    {"combo": "L1+Down", "label": "Lower 5 cm"},
                    {"combo": "L1+Right", "label": "Lean +0.1 rad"},
                    {"combo": "L1+Left", "label": "Lean -0.1 rad"},
                    {"combo": "L1+X", "label": "Reach low (0.52 m, 0.4 rad)"},
                    {"combo": "L1+Y", "label": "Stretch up (0.73 m)"},
                    {"combo": "L1+B", "label": "Stand (0.70 m, upright)"},
                ]},
            ],
            "notice": {"title": "Our leg controller (tools/wbc)",
                       "text": "Sticks walk (up to 0.4 m/s). L1 + D-pad changes height and lean; L1+X reaches low, "
                               "L1+Y stretches up, L1+B stands. While walking, height stays at 0.62 m or more and the "
                               "lean at 0.2 rad or less, as in training. Arms: the Follow mode's arm-SDK stream."},
        },
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("onnx", help="exported policy (play.py --onnx)")
    ap.add_argument("--name", default=None, help="pack name (default: the file's stem)")
    ap.add_argument("--out", default=str(PACKS / "r1ai"), help="folder the pack folder goes in")
    ap.add_argument("--gait-freq", type=float, default=1.5, help="gait clock, Hz (training drew 1.3-1.8)")
    ap.add_argument("--cmd-delay", type=float, default=0.0,
                    help="s the previous PD target stays on the motors each step (0.02 = one whole step, the most training saw)")
    ap.add_argument("--noise", action="store_true",
                    help="sensor noise as in training (uniform, the scales of the run's config.json next to the .onnx)")
    args = ap.parse_args(argv)
    src = Path(args.onnx)
    name = args.name or src.stem
    dst = Path(args.out).expanduser() / name
    if dst.exists():
        shutil.rmtree(dst)
    (dst / "checkpoints").mkdir(parents=True)
    ckpt = f"checkpoints/{name}.onnx"
    shutil.copyfile(src, dst / ckpt)
    base = f"r1ai_wbc/{name}"
    noise = None
    if args.noise:
        nc = json.loads(src.with_suffix(".config.json").read_text())["env"]["noise_config"]
        noise = {k: float(v) * float(nc["level"]) for k, v in nc["scales"].items()}
        noise["joint_pos_bias"] = float(nc["joint_pos_bias"])
    (dst / "config.yaml").write_text(
        "# r1ai: our own leg policy (tools/wbc/make_pack.py), run by sim/mujoco-web/src/r1ai/wbc.ts\n"
        + yaml.safe_dump(pack_config(base, ckpt, args.gait_freq, args.cmd_delay, noise), sort_keys=False, width=120))
    (dst / "pack.json").write_text(json.dumps({
        "schemaVersion": 1, "group": "r1ai_wbc", "robot": "r1_air", "family": "r1ai_wbc", "baseName": base,
        "config": "config.yaml", "checkpoints": [{"id": name, "file": ckpt}],
    }, indent=2) + "\n")
    print(dst)


if __name__ == "__main__":
    main()
