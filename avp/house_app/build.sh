#!/bin/bash
# Build G1 House. Never launches anything: opening an app on the headset takes the immersive space from whoever is using it. Open it from the home view.
#
#   avp/house_app/build.sh test                 the logic's tests, and the parser on the real asset, on this Mac
#   avp/house_app/build.sh preview <dir> [view...]   pictures through the app's RealityKit code, offscreen on this Mac
#   avp/house_app/build.sh check                compile for the headset, no signing
#   TEAM=ABCDE12345 avp/house_app/build.sh signed    build and sign (no headset needed if a device is registered)
#   TEAM=ABCDE12345 avp/house_app/build.sh           build, sign and install on the paired headset
#
# House: built from the simulator on demand (export_house.py); gitignored, it holds Unitree's and SimReady's geometry. EXPORT=1 rebuilds it.
# Signing: as avp/app/build.sh: an App Store Connect key in ~/.appstoreconnect/, none of which belongs in this repo. Build products in ~/.cache.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
cd "$HERE"
OUT="$HOME/.cache/g1house-build"
SWIFTPM="$HOME/.cache/g1house-swiftpm"
BUNDLE_ID="${BUNDLE_ID:-ai.proptonomy.g1house}"
MODE="${1:-device}"
ASSET="G1House/Generated/house.g1h"
[ -f "$HOME/.cache/r1ai/avp_native/lib/xros/libmujoco_engine.a" ] || ../native/build_mujoco.sh
if [ ! -s "$ASSET" ] || [ ! -s G1House/Generated/Robot/house.mjb ] || [ "${EXPORT:-0}" = "1" ]; then
  R1AI_G1_POLICY=groot "$ROOT/sim/household/.venv/bin/python" export_house.py
  bake/build.sh
  "$SWIFTPM/house-bake" "$HOME/.cache/g1house/house_raw.g1h" "$ASSET" --spp "${BAKE_SPP:-4096}"
fi
ARGS=(-project G1House.xcodeproj -scheme G1House -configuration Release -derivedDataPath "$OUT")
case "$MODE" in
  test)    exec swift test --scratch-path "$SWIFTPM" ;;
  preview) shift; swift build --scratch-path "$SWIFTPM" --product house-preview; exec "$SWIFTPM/debug/house-preview" "$@" ;;
  check)   exec xcodebuild "${ARGS[@]}" -sdk xros -destination 'generic/platform=visionOS' CODE_SIGNING_ALLOWED=NO build ;;
  device|signed) ;;
  *) echo "usage: build.sh [test|preview|check|signed]"; exit 2 ;;
esac
: "${TEAM:?Set TEAM to your Apple team id}"
KEY_DIR="$HOME/.appstoreconnect"
KEY_ARGS=()
KEY_FILE="$(ls "$KEY_DIR"/private_keys/AuthKey_${ASC_KEY_ID:-*}.p8 2>/dev/null | head -1 || true)"
if [ -n "$KEY_FILE" ] && [ -s "$KEY_DIR/issuer_id" ]; then
  KEY_ID="$(basename "$KEY_FILE" .p8)"; KEY_ID="${KEY_ID#AuthKey_}"
  KEY_ARGS=(-authenticationKeyPath "$KEY_FILE" -authenticationKeyID "$KEY_ID" -authenticationKeyIssuerID "$(cat "$KEY_DIR/issuer_id")")
fi
SIGN=(DEVELOPMENT_TEAM="$TEAM" PRODUCT_BUNDLE_IDENTIFIER="$BUNDLE_ID" CODE_SIGN_STYLE=Automatic)
DEST=(-destination "generic/platform=visionOS")
xcodebuild "${ARGS[@]}" "${DEST[@]}" -allowProvisioningUpdates ${KEY_ARGS[@]+"${KEY_ARGS[@]}"} "${SIGN[@]}" build
APP="$OUT/Build/Products/Release-xros/G1House.app"
[ -s "$APP/house.g1h" ] && [ -s "$APP/house.mjb" ] && [ -s "$APP/robot_render.g1h" ] || { echo "the assets didn't make it into the app"; exit 1; }
[ "$MODE" = signed ] && exit 0
DEVICE="${DEVICE:-$(xcrun devicectl list devices 2>/dev/null | awk '/Apple Vision Pro|RealityDevice/ {for (i=1;i<=NF;i++) if ($i ~ /^[0-9A-F]{8}-/) print $i}' | head -1)}"
[ -n "$DEVICE" ] || { echo "No Vision Pro paired."; xcrun devicectl list devices; exit 1; }
xcrun devicectl device install app --device "$DEVICE" "$APP"
echo "Installed. Not launched: open G1 House from the headset's home view."
