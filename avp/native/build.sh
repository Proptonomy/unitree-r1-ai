#!/bin/bash
# Build Robot World and put it on the Vision Pro. It never launches it: opening an immersive space would take the headset from whoever wears it.
#
#   avp/native/build.sh check      compile for the headset, no signing
#   avp/native/build.sh sim        compile for the simulator
#   avp/native/build.sh signed     build and sign
#   avp/native/build.sh            build, sign and install on the paired headset. Refuses while Robot World is running there
#   avp/native/build.sh report     fetch the timing reports the app wrote on the headset, into ~/.cache/r1ai/avp_native/device/
#
# TEAM: your Apple team id (default the Proptonomy one). Signing works as avp/app/build.sh: an App Store Connect key in ~/.appstoreconnect when there is one.
# Before the first build: avp/native/build_mujoco.sh, and sim/household/fetch.sh for the models. Assets are re-exported when missing.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
OUT="$HOME/.cache/r1ai/avp_native/build"
TEAM="${TEAM:-T47M9TK97G}"
BUNDLE_ID="${BUNDLE_ID:-ai.proptonomy.g1sim}"
MODE="${1:-device}"
device_id() {
  xcrun devicectl list devices 2>/dev/null | awk '/Apple Vision Pro|RealityDevice/ {for (i=1;i<=NF;i++) if ($i ~ /^[0-9A-F]{8}-/) print $i}' | head -1
}
if [ "$MODE" = report ]; then
  DEVICE="$(device_id)"
  DEST="$HOME/.cache/r1ai/avp_native/device"
  mkdir -p "$DEST"
  xcrun devicectl device copy from --device "$DEVICE" --domain-type appDataContainer --domain-identifier "$BUNDLE_ID" --source Documents --destination "$DEST" 2>&1 | tail -2
  find "$DEST" -maxdepth 2 | head -30
  exit 0
fi
[ -f "$HOME/.cache/r1ai/avp_native/lib/xros/libmujoco_engine.a" ] || ./build_mujoco.sh
if [ ! -f G1Assets/robots/g1/robot.json ]; then
  R1AI_G1_POLICY=groot ../../sim/household/.venv/bin/python tools/robots.py
fi
[ -f G1Assets/trivial.mjb ] || R1AI_G1_POLICY=groot ../../sim/household/.venv/bin/python tools/export_assets.py
R1AI_G1_POLICY=groot ../../sim/household/.venv/bin/python tools/bundle_assets.py
ARGS=(-project G1Sim.xcodeproj -scheme G1Sim -configuration Release -derivedDataPath "$OUT")
case "$MODE" in
  check) exec xcodebuild "${ARGS[@]}" -sdk xros -destination 'generic/platform=visionOS' CODE_SIGNING_ALLOWED=NO build ;;
  sim)   exec xcodebuild "${ARGS[@]}" -sdk xrsimulator -destination 'generic/platform=visionOS Simulator' ARCHS=arm64 ONLY_ACTIVE_ARCH=NO CODE_SIGNING_ALLOWED=NO build ;;
  device|signed) ;;
  *) echo "usage: build.sh [check|sim|signed|report]"; exit 2 ;;
esac
KEY_DIR="$HOME/.appstoreconnect"
KEY_ARGS=()
KEY_FILE="$(ls "$KEY_DIR"/private_keys/AuthKey_${ASC_KEY_ID:-*}.p8 2>/dev/null | head -1 || true)"
if [ -n "$KEY_FILE" ] && [ -s "$KEY_DIR/issuer_id" ]; then
  KEY_ID="$(basename "$KEY_FILE" .p8)"; KEY_ID="${KEY_ID#AuthKey_}"
  KEY_ARGS=(-authenticationKeyPath "$KEY_FILE" -authenticationKeyID "$KEY_ID" -authenticationKeyIssuerID "$(cat "$KEY_DIR/issuer_id")")
fi
SIGN=(DEVELOPMENT_TEAM="$TEAM" PRODUCT_BUNDLE_IDENTIFIER="$BUNDLE_ID" CODE_SIGN_STYLE=Automatic)
if [ "$MODE" = signed ]; then
  exec xcodebuild "${ARGS[@]}" -destination "generic/platform=visionOS" -allowProvisioningUpdates ${KEY_ARGS[@]+"${KEY_ARGS[@]}"} "${SIGN[@]}" build
fi
DEVICE="$(device_id)"
[ -n "$DEVICE" ] || { echo "No Vision Pro paired."; xcrun devicectl list devices; exit 1; }
xcodebuild "${ARGS[@]}" -destination "id=$DEVICE" -allowProvisioningUpdates -allowProvisioningDeviceRegistration ${KEY_ARGS[@]+"${KEY_ARGS[@]}"} "${SIGN[@]}" build
# Installing over a running app kills it, with whoever's in it. INSTALL_ANYWAY=1 when you know nobody is.
if [ "${INSTALL_ANYWAY:-0}" != 1 ] && xcrun devicectl device info processes --device "$DEVICE" 2>/dev/null | grep -q 'G1Sim.app/G1Sim'; then
  echo "Built and signed, NOT installed: Robot World is running on the headset. Close it (look up, tap the dot, close its window) and run this again, or INSTALL_ANYWAY=1."
  exit 3
fi
xcrun devicectl device install app --device "$DEVICE" "$OUT/Build/Products/Release-xros/G1Sim.app"
echo "Installed, not launched: open G1 Sim from the headset's app grid."
