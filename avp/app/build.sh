#!/bin/bash
# Build AVPCapture and install it on the Vision Pro.
#
#   avp/app/build.sh check                 compile for the headset, no signing (works without a headset)
#   avp/app/build.sh sim                   compile for the simulator
#   TEAM=ABCDE12345 avp/app/build.sh       build, sign, install and launch on the paired headset
#
# TEAM: your Apple team id (Xcode > Settings > Accounts). Any Apple ID works, a free one's builds last 7 days.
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
  device) ;;
  *) echo "usage: build.sh [check|sim]"; exit 2 ;;
esac
: "${TEAM:?Set TEAM to your Apple team id: Xcode > Settings > Accounts}"
EXTRA=()
if [ "${AVP_CAMERA:-0}" = "1" ]; then
  [ -f AVPCapture/Enterprise.license ] || { echo "AVP_CAMERA=1 needs AVPCapture/Enterprise.license"; exit 1; }
  EXTRA+=(CODE_SIGN_ENTITLEMENTS=AVPCapture/AVPCapture.camera.entitlements)
fi
DEVICE="$(xcrun devicectl list devices 2>/dev/null | awk '/Apple Vision Pro|RealityDevice|RealityDevice[0-9]/ {for (i=1;i<=NF;i++) if ($i ~ /^[0-9A-F]{8}-/) print $i}' | head -1)"
[ -n "$DEVICE" ] || { echo "No Vision Pro paired: Settings > General > Remote Devices on the headset, then Xcode > Window > Devices and Simulators."; xcrun devicectl list devices; exit 1; }
xcodebuild "${ARGS[@]}" -destination "generic/platform=visionOS" -allowProvisioningUpdates \
  DEVELOPMENT_TEAM="$TEAM" PRODUCT_BUNDLE_IDENTIFIER="$BUNDLE_ID" CODE_SIGN_STYLE=Automatic ${EXTRA[@]+"${EXTRA[@]}"} build
APP="$OUT/Build/Products/Debug-xros/AVPCapture.app"
xcrun devicectl device install app --device "$DEVICE" "$APP"
xcrun devicectl device process launch --device "$DEVICE" "$BUNDLE_ID"
