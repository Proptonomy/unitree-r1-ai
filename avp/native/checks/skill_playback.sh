#!/bin/bash
# Compile the real native Core, then check JSON, timing and both robot policies.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
NATIVE="$HERE/.."
ROOT="$HOME/.cache/r1ai/avp_native"
OUT="${SKILL_CHECK_OUT:-$ROOT/skill_check}"
mkdir -p "$OUT"
xcrun -sdk macosx swiftc -O -wmo -swift-version 5 -target arm64-apple-macos26.0 -parse-as-library \
  -import-objc-header "$NATIVE/G1Sim/Bridging.h" -Xcc -I"$ROOT/include" -I "$ROOT/include" \
  "$NATIVE/G1Sim/Core/"*.swift "$NATIVE/../house_app/G1House/Logic/"*.swift "$HERE/SkillPlaybackCheck.swift" \
  -L "$ROOT/lib/macos" -lmujoco_engine -lc++ -o "$OUT/skill-playback-check"
"$OUT/skill-playback-check" "${1:-$NATIVE/G1Assets}"
