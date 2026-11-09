#!/bin/bash
# The command-line check of the port, built from the same Swift the app compiles, against the macOS slice of the engine (../build_mujoco.sh).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
HOUSE="$HERE/../../house_app"       # house-walk owns what's compiled from here: it's used as it is, never copied
ROOT="$HOME/.cache/r1ai/avp_native"
OUT="$ROOT/bin"
mkdir -p "$OUT"
xcrun -sdk macosx swiftc -O -wmo -swift-version 5 -target arm64-apple-macos26.0 -module-name g1simcheck \
  -import-objc-header "$HERE/../G1Sim/Bridging.h" -Xcc -I"$ROOT/include" -I "$ROOT/include" \
  "$HERE/../G1Sim/Core/"*.swift "$HOUSE/G1House/Logic/"*.swift "$HOUSE/G1House/Scene/HouseBuilder.swift" "$HERE/../G1Sim/RobotView.swift" "$HERE/../G1Sim/WorldStage.swift" "$HERE/../G1Sim/Game/"*.swift "$HERE/"*.swift \
  -L "$ROOT/lib/macos" -lmujoco_engine -lc++ -o "$OUT/g1sim-check"
echo "$OUT/g1sim-check"
