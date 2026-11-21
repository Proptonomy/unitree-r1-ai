#!/bin/bash
# Depth Pro 2 Core ML benchmark for the Vision Pro. Builds, signs and installs; never launches (opening an app on the
# headset interrupts whoever is wearing it): open "DepthBench" from the home view, wait for "done", then
#   avp_bench/build.sh fetch     copies Documents/ (results.json, out_*.f16) to out/avp/ for compare.py
#
#   TEAM=T47M9TK97G avp_bench/build.sh          build, sign, install on the paired headset
#   avp_bench/build.sh check                    compile for visionOS, no signing
# Needs: xcodegen (brew), the Core ML packages in Models/ and the frame in Resources/ (prepare.py), the App Store
# Connect key in ~/.appstoreconnect/ as avp/app/build.sh uses it.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
OUT="$HOME/.cache/depthbench-build"
BUNDLE_ID="${BUNDLE_ID:-ai.proptonomy.depthbench}"
MODE="${1:-device}"
DEVICE="${DEVICE:-$(xcrun devicectl list devices 2>/dev/null | awk '/RealityDevice/ && /physical/ {for (i=1;i<=NF;i++) if ($i ~ /^[0-9A-F]{8}-/) print $i}' | head -1)}"
if [ "$MODE" = fetch ]; then
  mkdir -p ../out/avp
  xcrun devicectl device copy from --device "$DEVICE" --domain-type appDataContainer --domain-identifier "$BUNDLE_ID" \
    --source Documents --destination ../out/avp
  ls -la ../out/avp; exit 0
fi
xcodegen generate --quiet
ARGS=(-project DepthBench.xcodeproj -scheme DepthBench -configuration Release -derivedDataPath "$OUT")
if [ "$MODE" = check ]; then
  exec xcodebuild "${ARGS[@]}" -sdk xros -destination 'generic/platform=visionOS' CODE_SIGNING_ALLOWED=NO build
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
APP="$OUT/Build/Products/Release-xros/DepthBench.app"
ls "$APP" | grep -q mlmodelc || { echo "the Core ML models didn't make it into the app"; exit 1; }
[ -n "$DEVICE" ] || { echo "No Vision Pro paired."; exit 1; }
xcrun devicectl device install app --device "$DEVICE" "$APP"
echo "Installed. Not launched: open DepthBench from the headset's home view, wait for 'done', then: avp_bench/build.sh fetch"
