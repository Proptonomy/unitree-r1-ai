#!/bin/bash
# The light bake: the app's own parser and the bake's files, compiled with optimisation. Runs on the Mac's GPU.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$HOME/.cache/g1house-swiftpm"
mkdir -p "$OUT"
xcrun -sdk macosx swiftc -O -wmo -swift-version 5 -target arm64-apple-macos15.0 -module-name housebake \
  "$HERE/../G1House/Logic/"*.swift "$HERE/"*.swift -o "$OUT/house-bake"
echo "$OUT/house-bake"
