#!/bin/bash
# A scripted person doing the chores in the real model and the app's own Swift, on this Mac, faster than real time. Against the macOS slice of the engine (avp/native/build_mujoco.sh).
#   avp/house_app/robot_check/build.sh && ~/.cache/g1house-swiftpm/house-robot-check avp/house_app/G1House/Generated/Robot
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
APP="$HERE/../G1House"
ROOT="$HOME/.cache/r1ai/avp_native"
OUT="$HOME/.cache/g1house-swiftpm"
mkdir -p "$OUT"
xcrun -sdk macosx swiftc -O -wmo -swift-version 5 -target arm64-apple-macos26.0 -module-name houserobotcheck \
  -import-objc-header "$APP/Bridging.h" -Xcc -I"$ROOT/include" -I "$ROOT/include" \
  "$APP/SimCore/"*.swift "$APP/Logic/"*.swift "$APP/Robot/"*.swift "$APP/Scene/"*.swift "$HERE/"*.swift \
  -L "$ROOT/lib/macos" -lmujoco_engine -lc++ -o "$OUT/house-robot-check"
echo "$OUT/house-robot-check"
