#!/bin/bash
# Robot World for the Mac: the headset app's worlds, robots, tasks, game, menu and panel, from the same Swift (compiled by path, as mac/build.sh does,
# never copied), in a window with a keyboard-and-mouse person. Not in the visionOS target: G1Sim.xcodeproj never sees this folder.
#
#   avp/native/MacApp/build.sh            build ~/.cache/r1ai/avp_native/macapp/Robot World.app
#   avp/native/MacApp/build.sh open       build and open it
#
# The app reads a clone of avp/native/G1Assets in its bundle (build.sh at avp/native fills it; this never rebuilds worlds),
# and writes recordings, the game's progress and timing.jsonl to ~/.cache/r1ai/avp_native/mac_documents/, never ~/Documents.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
NATIVE="$HERE/.."
HOUSE="$NATIVE/../house_app"
ROOT="$HOME/.cache/r1ai/avp_native"
OUT="${ROBOT_WORLD_BUILD_OUT:-$ROOT/macapp}"
APP="$OUT/Robot World.app"
[ -f "$ROOT/lib/macos/libmujoco_engine.a" ] || "$NATIVE/build_mujoco.sh"
[ -d "$NATIVE/G1Assets/robots" ] || { echo "No avp/native/G1Assets: run avp/native/build.sh check (or tools/bundle_assets.py) first."; exit 1; }
mkdir -p "$OUT" "$APP/Contents/MacOS" "$APP/Contents/Resources"
xcrun -sdk macosx swiftc -O -wmo -swift-version 5 -target arm64-apple-macos26.0 -module-name RobotWorldMac -parse-as-library \
  -import-objc-header "$NATIVE/G1Sim/Bridging.h" -Xcc -I"$ROOT/include" -I "$ROOT/include" \
  "$NATIVE/G1Sim/Core/"*.swift "$HOUSE/G1House/Logic/"*.swift "$HOUSE/G1House/Scene/HouseBuilder.swift" \
  "$NATIVE/G1Sim/RobotView.swift" "$NATIVE/G1Sim/WorldStage.swift" "$NATIVE/G1Sim/Game/"*.swift "$NATIVE/G1Sim/Game/App/"*.swift \
  "$NATIVE/G1Sim/AppModel.swift" "$NATIVE/G1Sim/Panel.swift" "$NATIVE/G1Sim/OnlineSkillsView.swift" \
  "$HERE/"*.swift \
  -L "$ROOT/lib/macos" -lmujoco_engine -lc++ -o "$APP/Contents/MacOS/RobotWorld"
# A clone (APFS: no extra disk), not a link: a link into ~/Documents makes macOS hold the app on a Documents-folder permission prompt.
rm -rf "$APP/Contents/Resources/G1Assets"
cp -cR "$NATIVE/G1Assets" "$APP/Contents/Resources/G1Assets"
cat > "$APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleIdentifier</key><string>ai.proptonomy.g1sim.mac</string>
  <key>CFBundleName</key><string>Robot World</string>
  <key>CFBundleDisplayName</key><string>Robot World</string>
  <key>CFBundleExecutable</key><string>RobotWorld</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>mac $(git -C "$HERE" rev-parse --short HEAD)</string>
  <key>CFBundleVersion</key><string>1</string>
  <key>LSMinimumSystemVersion</key><string>26.0</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSPrincipalClass</key><string>NSApplication</string>
</dict></plist>
PLIST
echo "$APP"
if [ "${1:-}" = open ]; then open "$APP"; fi
