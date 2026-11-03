#!/usr/bin/env bash
# Fetch the robot models and Unitree's policies into ~/.cache/r1ai/household (nothing from Unitree is committed),
# and make the venv. MuJoCo is pinned to tools/wbc's version.
set -euo pipefail
C="${R1AI_HOUSEHOLD_CACHE:-$HOME/.cache/r1ai/household}"
mkdir -p "$C"
cd "$C"
if [ ! -d mujoco_menagerie ]; then
  git clone -q --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie
  git -C mujoco_menagerie sparse-checkout set unitree_g1
fi
if [ ! -d unitree_rl_lab ]; then
  git clone -q --depth 1 --filter=blob:none --sparse https://github.com/unitreerobotics/unitree_rl_lab
  git -C unitree_rl_lab sparse-checkout set deploy/robots/g1_29dof deploy/include
fi
if [ ! -d unitree_ros ]; then      # Dex5-1 five-finger hands (dex5.py), BSD-3
  git clone -q --depth 1 --filter=blob:none --sparse https://github.com/unitreerobotics/unitree_ros
  git -C unitree_ros sparse-checkout set robots/dexterous_hand_description/dex5_1
fi
if [ ! -d unitree_mujoco ]; then
  git clone -q --depth 1 https://github.com/unitreerobotics/unitree_mujoco
fi
cd "$(dirname "$0")"
[ -d .venv ] || uv venv -q --python 3.12 .venv
uv pip install -q --python .venv/bin/python -r requirements.txt
echo "ok: $C"
