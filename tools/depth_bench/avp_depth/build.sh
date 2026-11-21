#!/bin/bash
# R1 Depth for the Vision Pro. Builds, signs and installs; never launches on the headset (opening an app there interrupts
# whoever is wearing it): open "R1 Depth" from the home view.
#   TEAM=T47M9TK97G avp_depth/build.sh          build, sign, install on the paired headset
#   avp_depth/build.sh check                    compile for visionOS, no signing
#   avp_depth/build.sh sim [--open-space] [--table]   build for the visionOS simulator, install and launch it there
#   avp_depth/build.sh fetch                    copy the app's Documents (log.jsonl, scans) to out/avp_depth/
# Needs: xcodegen (brew), prepare.py's Models/ and Resources/, the App Store Connect key in ~/.appstoreconnect/ as
# avp/app/build.sh uses it.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
OUT="$HOME/.cache/r1depth-build"
BUNDLE_ID="${BUNDLE_ID:-ai.proptonomy.r1depth}"
MODE="${1:-device}"
DEVICE="${DEVICE:-$(xcrun devicectl list devices 2>/dev/null | awk '/RealityDevice/ && /physical/ {for (i=1;i<=NF;i++) if ($i ~ /^[0-9A-F]{8}-/) print $i}' | head -1)}"
if [ "$MODE" = fetch ]; then
  mkdir -p ../out/avp_depth
  xcrun devicectl device copy from --device "$DEVICE" --domain-type appDataContainer --domain-identifier "$BUNDLE_ID" \
    --source Documents --destination ../out/avp_depth
  ls -la ../out/avp_depth; exit 0
fi
[ -f Resources/rect_map.f32 ] && ls Models/*.mlpackage >/dev/null 2>&1 || { echo "run prepare.py first"; exit 1; }
xcodegen generate --quiet
ARGS=(-project R1Depth.xcodeproj -scheme R1Depth -configuration Release -derivedDataPath "$OUT")
if [ "$MODE" = check ]; then
  exec xcodebuild "${ARGS[@]}" -sdk xros -destination 'generic/platform=visionOS' CODE_SIGNING_ALLOWED=NO build
fi
if [ "$MODE" = sim ]; then
  SIM="${SIM:-$(xcrun simctl list devices available | awk -F'[()]' '/Apple Vision Pro/ {print $2; exit}')}"
  xcrun simctl boot "$SIM" 2>/dev/null || true
  open -a Simulator 2>/dev/null || true
  xcodebuild "${ARGS[@]}" -sdk xrsimulator -destination "id=$SIM" CODE_SIGNING_ALLOWED=NO build | tail -2
  xcrun simctl install "$SIM" "$OUT/Build/Products/Release-xrsimulator/R1Depth.app"
  xcrun simctl terminate "$SIM" "$BUNDLE_ID" 2>/dev/null || true
  exec xcrun simctl launch "$SIM" "$BUNDLE_ID" "${@:2}"
fi
: "${TEAM:?Set TEAM to your Apple team id}"
KEY_DIR="$HOME/.appstoreconnect"
KEY_ARGS=()
KEY_FILE="$(ls "$KEY_DIR"/private_keys/AuthKey_*.p8 2>/dev/null | head -1 || true)"
if [ -n "$KEY_FILE" ] && [ -s "$KEY_DIR/issuer_id" ]; then
  KEY_ID="$(basename "$KEY_FILE" .p8)"; KEY_ID="${KEY_ID#AuthKey_}"
  KEY_ARGS=(-authenticationKeyPath "$KEY_FILE" -authenticationKeyID "$KEY_ID" -authenticationKeyIssuerID "$(cat "$KEY_DIR/issuer_id")")
fi
xcodebuild "${ARGS[@]}" -destination "generic/platform=visionOS" -allowProvisioningUpdates ${KEY_ARGS[@]+"${KEY_ARGS[@]}"} \
  DEVELOPMENT_TEAM="$TEAM" PRODUCT_BUNDLE_IDENTIFIER="$BUNDLE_ID" CODE_SIGN_STYLE=Automatic build | tail -5
APP="$OUT/Build/Products/Release-xros/R1Depth.app"
ls "$APP" | grep -q mlmodelc || { echo "the Core ML models didn't make it into the app"; exit 1; }
[ -n "$DEVICE" ] || { echo "No Vision Pro paired."; exit 1; }
xcrun devicectl device install app --device "$DEVICE" "$APP"
echo "Installed. Not launched: open R1 Depth from the headset's home view. Afterwards: avp_depth/build.sh fetch"
