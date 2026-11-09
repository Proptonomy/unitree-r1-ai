#!/bin/bash
# Copy the lossless takes off the headset. Each lands in <out>/<take>/ (tracks.avp, meta.json, any camera files).
#   avp/app/fetch_takes.sh [out]    default: sim/household/data/human_demos/avp_device
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="${1:-$ROOT/sim/household/data/human_demos/avp_device}"
BUNDLE_ID="${BUNDLE_ID:-ai.proptonomy.avpcapture}"
DEVICE="$(xcrun devicectl list devices 2>/dev/null | awk '/Apple Vision Pro|RealityDevice/ {for (i=1;i<=NF;i++) if ($i ~ /^[0-9A-F]{8}-/) print $i}' | head -1)"
[ -n "$DEVICE" ] || { echo "No Vision Pro paired"; exit 1; }
mkdir -p "$OUT"
xcrun devicectl device copy from --device "$DEVICE" --domain-type appDataContainer --domain-identifier "$BUNDLE_ID" \
  --source Documents/takes --destination "$OUT"
echo "$OUT"; ls -1 "$OUT"
# the takes the Mac started: lossless tracks into the folder with their cameras
uv run --no-project --with numpy python "$ROOT/avp/mac/merge_takes.py" "$OUT"
