#!/bin/bash
# Build AVPCapture and install it on the Vision Pro.
#
#   avp/app/build.sh check                 compile for the headset, no signing (works without a headset)
#   avp/app/build.sh sim                   compile for the simulator
#   TEAM=ABCDE12345 avp/app/build.sh signed   build and sign only (tests signing, no headset needed if a device is registered)
#   TEAM=ABCDE12345 avp/app/build.sh       build, sign, install and launch on the paired headset
#
# TEAM: your Apple team id (Xcode > Settings > Accounts). Any Apple ID works, a free one's builds last 7 days.
# Signing: an App Store Connect key replaces the Xcode sign-in when ~/.appstoreconnect/private_keys/AuthKey_<id>.p8 and
# ~/.appstoreconnect/issuer_id exist (one key file only, or set ASC_KEY_ID). Neither belongs in this repo.
# BUNDLE_ID: if ai.proptonomy.avpcapture is taken on your team. AVP_CAMERA=1: use the enterprise entitlement, only with
# an approved licence: put the file at AVPCapture/Enterprise.license first.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
OUT="$HOME/.cache/avp-build"
BUNDLE_ID="${BUNDLE_ID:-ai.proptonomy.avpcapture}"
MODE="${1:-device}"
ARGS=(-project AVPCapture.xcodeproj -scheme AVPCapture -derivedDataPath "$OUT")
case "$MODE" in
  check) exec xcodebuild "${ARGS[@]}" -sdk xros -destination 'generic/platform=visionOS' CODE_SIGNING_ALLOWED=NO build ;;
  sim)   exec xcodebuild "${ARGS[@]}" -sdk xrsimulator -destination 'generic/platform=visionOS Simulator' CODE_SIGNING_ALLOWED=NO build ;;
  device|signed) ;;
  *) echo "usage: build.sh [check|sim|signed]"; exit 2 ;;
esac
TEAM="${TEAM:-}"
if [ -z "$TEAM" ]; then
  TEAM="$(security find-certificate -a -c "Apple Development" -p 2>/dev/null | openssl x509 -noout -subject 2>/dev/null | sed -n 's/.*OU=\([A-Z0-9]\{10\}\).*/\1/p' | head -1 || true)"
fi
: "${TEAM:?Set TEAM to your Apple team id: Xcode > Settings > Accounts}"
EXTRA=()
if [ "${AVP_CAMERA:-0}" = "1" ]; then
  [ -f AVPCapture/Enterprise.license ] || { echo "AVP_CAMERA=1 needs AVPCapture/Enterprise.license"; exit 1; }
  EXTRA+=(CODE_SIGN_ENTITLEMENTS=AVPCapture/AVPCapture.camera.entitlements)
fi
KEY_DIR="$HOME/.appstoreconnect"
KEY_ARGS=()
KEY_FILE="$(ls "$KEY_DIR"/private_keys/AuthKey_${ASC_KEY_ID:-*}.p8 2>/dev/null | head -1 || true)"
if [ -n "$KEY_FILE" ] && [ -s "$KEY_DIR/issuer_id" ]; then
  KEY_ID="$(basename "$KEY_FILE" .p8)"; KEY_ID="${KEY_ID#AuthKey_}"
  KEY_ARGS=(-authenticationKeyPath "$KEY_FILE" -authenticationKeyID "$KEY_ID" -authenticationKeyIssuerID "$(cat "$KEY_DIR/issuer_id")")
fi
SIGN=(DEVELOPMENT_TEAM="$TEAM" PRODUCT_BUNDLE_IDENTIFIER="$BUNDLE_ID" CODE_SIGN_STYLE=Automatic)
if [ "$MODE" = signed ]; then
  exec xcodebuild "${ARGS[@]}" -destination "generic/platform=visionOS" -allowProvisioningUpdates \
    ${KEY_ARGS[@]+"${KEY_ARGS[@]}"} "${SIGN[@]}" ${EXTRA[@]+"${EXTRA[@]}"} build
fi
DEVICE="${DEVICE:-$(xcrun devicectl list devices 2>/dev/null | awk '$NF == "physical" && /Apple Vision Pro|RealityDevice/ {for (i=1;i<=NF;i++) if ($i ~ /^[0-9A-F]{8}-/) {print $i; exit}}')}"
[ -n "$DEVICE" ] || { echo "No physical Vision Pro paired: Settings > General > Remote Devices on the headset, then Xcode > Window > Devices and Simulators."; xcrun devicectl list devices; exit 1; }
# A specific destination, so a team with no devices yet can register this headset and get a development profile.
xcodebuild "${ARGS[@]}" -destination "id=$DEVICE" -allowProvisioningUpdates -allowProvisioningDeviceRegistration \
  ${KEY_ARGS[@]+"${KEY_ARGS[@]}"} "${SIGN[@]}" ${EXTRA[@]+"${EXTRA[@]}"} build
APP="$OUT/Build/Products/Debug-xros/AVPCapture.app"
if ! xcrun devicectl device install app --device "$DEVICE" "$APP"; then
  echo "Headset $DEVICE is paired, and the signed app is ready at $APP."
  echo "Wake / put on the Apple Vision Pro on the same Wi-Fi, then re-run: avp/app/build.sh"
  exit 1
fi
xcrun devicectl device process launch --device "$DEVICE" "$BUNDLE_ID" || true
