#!/bin/bash
# Build VisionProTeleop's Tracking Streamer (MIT) from source, under your team, without the App Store: for avp_stream's
# MuJoCo-in-the-room and ArUco markers. NOT YET BUILT OR RUN: compile and test before relying on it.
#
#   avp/tracking_streamer/sideload.sh prepare          clone (.deps/avp/VisionProTeleop) and patch a copy
#   TEAM=ABCDE12345 avp/tracking_streamer/sideload.sh  build, sign, install
#
# The project is signed for its author's team, with iCloud, CloudKit and keychain-group entitlements tied to it. This strips
# those from a copy: recording to iCloud and sharing won't work, local recording should. Parts of the app use CloudKit
# (RecordingManager, CameraCalibrationManager and others); if it crashes at launch, those calls need guarding.
# The Swift packages include a large WebRTC binary: expect a slow first build on slow Wi-Fi.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SRC="$ROOT/.deps/avp/VisionProTeleop"
COPY="$ROOT/.deps/avp/TrackingStreamer-patched"
BUNDLE_ID="${BUNDLE_ID:-ai.proptonomy.trackingstreamer}"
prepare() {
  [ -d "$SRC" ] || git clone --depth 1 https://github.com/Improbable-AI/VisionProTeleop "$SRC"
  rm -rf "$COPY"; mkdir -p "$COPY"
  (cd "$SRC" && tar --exclude .git --exclude assets --exclude website --exclude docs -cf - .) | (cd "$COPY" && tar xf -)
  cat > "$COPY/Tracking Streamer/VisionProTeleop.entitlements" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict/></plist>
PLIST
  # the keychain group is the author's team; the package URL needs an ssh key otherwise
  sed -i '' 's/ATTMC2WVK2\.com\.younghyopark\.VisionProTeleop\.shared/com.younghyopark.VisionProTeleop.shared/' "$COPY/Tracking Streamer/KeychainManager.swift"
  sed -i '' 's#git@github.com:livekit/webrtc-xcframework.git#https://github.com/livekit/webrtc-xcframework.git#' "$COPY/Tracking Streamer.xcodeproj/project.pbxproj"
  echo "patched copy: $COPY"
}
if [ "${1:-}" = "prepare" ]; then prepare; exit 0; fi
if [ "${1:-}" = "check" ]; then
  [ -d "$COPY" ] || prepare
  cd "$COPY"
  exec xcodebuild -project "Tracking Streamer.xcodeproj" -scheme VisionProTeleop -sdk xros -destination 'generic/platform=visionOS' \
    -derivedDataPath "$HOME/.cache/avp-build-ts" CODE_SIGNING_ALLOWED=NO build
fi
: "${TEAM:?Set TEAM to your Apple team id}"
[ -d "$COPY" ] || prepare
cd "$COPY"
OUT="$HOME/.cache/avp-build-ts"
xcodebuild -project "Tracking Streamer.xcodeproj" -scheme VisionProTeleop -destination 'generic/platform=visionOS' -derivedDataPath "$OUT" \
  -allowProvisioningUpdates DEVELOPMENT_TEAM="$TEAM" PRODUCT_BUNDLE_IDENTIFIER="$BUNDLE_ID" CODE_SIGN_STYLE=Automatic build
DEVICE="$(xcrun devicectl list devices 2>/dev/null | awk '/Apple Vision Pro|RealityDevice/ {for (i=1;i<=NF;i++) if ($i ~ /^[0-9A-F]{8}-/) print $i}' | head -1)"
[ -n "$DEVICE" ] || { echo "No Vision Pro paired"; exit 1; }
xcrun devicectl device install app --device "$DEVICE" "$OUT/Build/Products/Debug-xros/"*.app
